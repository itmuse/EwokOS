"""RadixAttention KV cache — SGLang's signature prefix-reuse structure.

A radix tree keyed by page-aligned token tuples; every non-root node owns
one physical KV page (the model runner's paged pools carry the payload).
Requests sharing a prompt prefix walk the same tree path and share its
pages instead of re-prefilling — across turns, across requests, and
across a retract/re-admit cycle.

Bookkeeping rules (mirroring upstream RadixCache):
- only FULL pages enter the tree, and only after their K/V is computed
  (cache_unfinished_req runs after every model step), so a tree hit
  always points at valid cache contents;
- a running request lock-refs every tree node it uses (match + insert);
  locked nodes are never evicted;
- eviction is LRU over unlocked LEAVES only (a node becomes a leaf when
  all its children are gone), so eviction never breaks a live path;
- insert deduplicates: a private page whose content already has a tree
  node is freed and the request's block table swaps in the tree page.

Deviations from upstream: page-granular keys (page_size, default 16)
instead of token-level page_size=1, no host/device tiering, and the
disable_radix_cache flag replaces the ChunkCache fallback (matches
always miss, pages free on finish).
"""


class TreeNode:
    __slots__ = ("parent", "key", "children", "block_id", "lock_ref",
                 "last_access")

    def __init__(self, parent, key, block_id):
        self.parent = parent
        self.key = key              # page token tuple (root: ())
        self.children = {}          # page token tuple -> TreeNode
        self.block_id = block_id    # physical page id (root: None)
        self.lock_ref = 0           # running requests using this node
        self.last_access = 0        # LRU clock


class RadixCache:

    def __init__(self, num_pages, page_size, disable=False):
        if num_pages <= 0 or page_size <= 0:
            raise ValueError("num_pages and page_size must be positive")
        self.num_pages = num_pages
        self.page_size = page_size
        self.disable = disable
        self.root = TreeNode(None, (), None)
        self.free_ids = list(range(num_pages))
        self._clock = 0

    def _tick(self):
        self._clock += 1
        return self._clock

    # -- page pool -----------------------------------------------------------

    def num_free(self):
        return len(self.free_ids)

    def _walk(self):
        stack = [self.root]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(node.children.values())

    def num_evictable(self):
        """Pages reclaimable by evict(): a node is evictable iff its whole
        subtree is unlocked (children must be removable before it)."""
        if self.disable:
            return 0
        unlocked = {}

        def rec(node):
            ok = node.lock_ref == 0
            for c in node.children.values():
                ok = rec(c) and ok
            unlocked[node] = ok
            return ok

        rec(self.root)
        return sum(1 for n, ok in unlocked.items()
                   if ok and n is not self.root)

    def can_allocate(self, num):
        return self.num_free() + self.num_evictable() >= num

    def alloc_page(self):
        if not self.free_ids:
            self.evict(1)
        if not self.free_ids:
            return None
        return self.free_ids.pop()

    def free_page(self, bid):
        self.free_ids.append(bid)

    def evict(self, num):
        """Free up to num pages, LRU-first over unlocked leaves."""
        freed = 0
        while freed < num:
            leaf = None
            for node in self._walk():
                if node is self.root or node.lock_ref or node.children:
                    continue
                if leaf is None or node.last_access < leaf.last_access:
                    leaf = node
            if leaf is None:
                break
            del leaf.parent.children[leaf.key]
            self.free_ids.append(leaf.block_id)
            freed += 1
        return freed

    def flush(self):
        """Drop every unlocked cached page (running requests keep theirs)."""
        return self.evict(self.num_pages)

    # -- prefix matching -------------------------------------------------------

    def peek(self, tokens):
        """Longest cached prefix length (pages), no side effects."""
        if self.disable:
            return 0
        ps = self.page_size
        node = self.root
        hit = 0
        while hit + ps <= len(tokens):
            child = node.children.get(tuple(tokens[hit:hit + ps]))
            if child is None:
                break
            node = child
            hit += ps
        return hit

    def match_prefix(self, req, tokens):
        """Lock the cached prefix of tokens into req; returns hit tokens.

        The hit pages are appended to req.block_table and their nodes to
        req.locked_nodes; the caller releases them through release().
        """
        if self.disable:
            return 0
        ps = self.page_size
        node = self.root
        hit = 0
        t = self._tick()
        while hit + ps <= len(tokens):
            child = node.children.get(tuple(tokens[hit:hit + ps]))
            if child is None:
                break
            child.lock_ref += 1
            child.last_access = t
            req.locked_nodes.append(child)
            req.block_table.append(child.block_id)
            node = child
            hit += ps
        return hit

    def unmatch(self, req):
        """Undo a match_prefix without freeing anything (admission failed):
        the matched pages belong to the tree, not to the request."""
        for node in req.locked_nodes:
            node.lock_ref -= 1
        req.locked_nodes = []
        req.block_table = []

    # -- insertion / release ---------------------------------------------------

    def _insert(self, req, num_tokens):
        """Register every full page of req.tokens[:num_tokens] in the tree.

        Called AFTER the K/V payloads are written.  Nodes new to this
        request are lock-ref'd into req.locked_nodes; duplicate private
        pages are freed and swapped for the tree's page.
        """
        ps = self.page_size
        node = self.root
        t = self._tick()
        for i in range(num_tokens // ps):
            key = tuple(req.tokens[i * ps:(i + 1) * ps])
            child = node.children.get(key)
            if child is None:
                child = TreeNode(node, key, req.block_table[i])
                node.children[key] = child
            elif child.block_id != req.block_table[i]:
                # same content already cached: keep the tree page
                self.free_page(req.block_table[i])
                req.block_table[i] = child.block_id
            if child not in req.locked_nodes:
                child.lock_ref += 1
                req.locked_nodes.append(child)
            child.last_access = t
            node = child

    def cache_unfinished_req(self, req):
        if not self.disable:
            self._insert(req, req.num_computed_tokens)

    def release(self, req):
        """Unlock every held node and free the private partial-page tail.

        Tree-owned pages are never freed here: a full prefix hit can
        leave matched pages beyond num_computed_tokens // page_size
        (the last prompt token is always recomputed), and those pages
        belong to the tree, not to the request.
        """
        tree_pages = {n.block_id for n in req.locked_nodes}
        for node in req.locked_nodes:
            node.lock_ref -= 1
        req.locked_nodes = []
        n_full = 0 if self.disable \
            else req.num_computed_tokens // self.page_size
        for bid in req.block_table[n_full:]:
            if bid not in tree_pages:
                self.free_page(bid)
        req.block_table = []

    def cache_finished_req(self, req):
        """Cache prompt+output full pages, then drop the request's holds."""
        if not self.disable:
            self._insert(req, req.num_computed_tokens)
        self.release(req)