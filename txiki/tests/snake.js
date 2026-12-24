// Snake for EwokOS, drawn through the native tjsXwin binding.
//
// The JS side owns the game state and a 32-bit ARGB canvas; tjsXwin copies
// the canvas into an X window on present().  Run from an X terminal:
//
//   /bin/tjs run /home/root/snake.js
//
// Arrows steer, Enter/Space restarts after game over, Esc or the window close
// button quits.

const COLS = 28;
const ROWS = 20;
const CELL = 20;
const HUD_H = 40;
const WIDTH = COLS * CELL;
const HEIGHT = ROWS * CELL + HUD_H;

const COLOR_BG = 0xff0b1310;
const COLOR_HUD = 0xff16202a;
const COLOR_GRID = 0xff12301f;
const COLOR_WALL = 0xff2d6a46;
const COLOR_SNAKE = 0xff36d878;
const COLOR_HEAD = 0xff9bffc4;
const COLOR_FOOD = 0xffff4d4d;
const COLOR_TEXT = 0xffe8fff2;
const COLOR_DIM = 0xff87a99a;
const COLOR_OVER = 0xff08100c;

// 5x7 column-major font.  Only the characters used by the game.
const FONT = {
    '0': [ 0x3e, 0x51, 0x49, 0x45, 0x3e ],
    '1': [ 0x00, 0x42, 0x7f, 0x40, 0x00 ],
    '2': [ 0x42, 0x61, 0x51, 0x49, 0x46 ],
    '3': [ 0x21, 0x41, 0x45, 0x4b, 0x31 ],
    '4': [ 0x18, 0x14, 0x12, 0x7f, 0x10 ],
    '5': [ 0x27, 0x45, 0x45, 0x45, 0x39 ],
    '6': [ 0x3c, 0x4a, 0x49, 0x49, 0x30 ],
    '7': [ 0x01, 0x71, 0x09, 0x05, 0x03 ],
    '8': [ 0x36, 0x49, 0x49, 0x49, 0x36 ],
    '9': [ 0x06, 0x49, 0x49, 0x29, 0x1e ],
    'A': [ 0x7e, 0x11, 0x11, 0x11, 0x7e ],
    'C': [ 0x3e, 0x41, 0x41, 0x41, 0x22 ],
    'E': [ 0x7f, 0x49, 0x49, 0x49, 0x41 ],
    'G': [ 0x3e, 0x41, 0x49, 0x49, 0x7a ],
    'K': [ 0x7f, 0x08, 0x14, 0x22, 0x41 ],
    'M': [ 0x7f, 0x02, 0x0c, 0x02, 0x7f ],
    'N': [ 0x7f, 0x04, 0x08, 0x10, 0x7f ],
    'O': [ 0x3e, 0x41, 0x41, 0x41, 0x3e ],
    'P': [ 0x7f, 0x09, 0x09, 0x09, 0x06 ],
    'R': [ 0x7f, 0x09, 0x19, 0x29, 0x46 ],
    'S': [ 0x46, 0x49, 0x49, 0x49, 0x31 ],
    'T': [ 0x01, 0x01, 0x7f, 0x01, 0x01 ],
    'V': [ 0x1f, 0x20, 0x40, 0x20, 0x1f ],
    'W': [ 0x7f, 0x20, 0x18, 0x20, 0x7f ],
    ' ': [ 0x00, 0x00, 0x00, 0x00, 0x00 ],
};

const xwin = globalThis.tjsXwin;

if (!xwin) {
    throw new Error('tjsXwin is not available in this build');
}

function fillRect(x, y, w, h, color) {
    xwin.fillRect(x, y, w, h, color);
}

function textWidth(str, scale) {
    return str.length * 6 * scale - scale;
}

function drawText(str, x, y, scale, color) {
    for (let i = 0; i < str.length; i++) {
        const glyph = FONT[str[i]] || FONT[' '];
        const gx = x + i * 6 * scale;

        for (let col = 0; col < 5; col++) {
            const bits = glyph[col];

            for (let row = 0; row < 7; row++) {
                if (bits & (1 << row)) {
                    fillRect(gx + col * scale, y + row * scale, scale, scale, color);
                }
            }
        }
    }
}

function drawTextCentered(str, y, scale, color) {
    drawText(str, (WIDTH - textWidth(str, scale)) / 2, y, scale, color);
}

const ARROW_KEYS = {
    4: { x: 1, y: 0 },   // KEY_RIGHT
    5: { x: 0, y: -1 },  // KEY_UP
    19: { x: -1, y: 0 }, // KEY_LEFT
    24: { x: 0, y: 1 },  // KEY_DOWN
};

let snake;
let dir;
let nextDir;
let food;
let score;
let best = 0;
let gameOver;
let paused;
let started;
let tickMs;
let acc;
let last;

function cellFree(x, y) {
    return !snake.some(p => p.x === x && p.y === y);
}

function placeFood() {
    for (let tries = 0; tries < 2000; tries++) {
        const x = Math.floor(Math.random() * COLS);
        const y = Math.floor(Math.random() * ROWS);

        if (cellFree(x, y)) {
            return { x, y };
        }
    }

    // Board nearly full: scan deterministically.
    for (let y = 0; y < ROWS; y++) {
        for (let x = 0; x < COLS; x++) {
            if (cellFree(x, y)) {
                return { x, y };
            }
        }
    }
    return null;
}

function reset() {
    const cx = Math.floor(COLS / 2);
    const cy = Math.floor(ROWS / 2);

    snake = [
        { x: cx, y: cy },
        { x: cx - 1, y: cy },
        { x: cx - 2, y: cy },
        { x: cx - 3, y: cy },
    ];
    dir = { x: 1, y: 0 };
    nextDir = dir;
    score = 0;
    gameOver = false;
    paused = false;
    started = false;
    tickMs = 140;
    acc = 0;
    last = Date.now();
    food = placeFood();
}

function step() {
    dir = nextDir;

    const head = { x: snake[0].x + dir.x, y: snake[0].y + dir.y };

    if (head.x < 0 || head.y < 0 || head.x >= COLS || head.y >= ROWS) {
        return endGame();
    }

    const eating = food && head.x === food.x && head.y === food.y;
    const body = eating ? snake : snake.slice(0, -1);

    if (body.some(p => p.x === head.x && p.y === head.y)) {
        return endGame();
    }

    snake.unshift(head);
    if (eating) {
        score += 10;
        food = placeFood();
        tickMs = Math.max(70, 140 - Math.floor(score / 50) * 10);
    } else {
        snake.pop();
    }
    if (!food) {
        endGame();
    }
}

function endGame() {
    gameOver = true;
    best = Math.max(best, score);
}

function drawCell(x, y, color, inset = 2) {
    fillRect(x * CELL + inset, HUD_H + y * CELL + inset,
             CELL - inset * 2, CELL - inset * 2, color);
}

function draw() {
    xwin.clear(COLOR_BG);

    // Board.
    fillRect(0, HUD_H, WIDTH, ROWS * CELL, COLOR_BG);
    for (let x = 1; x < COLS; x++) {
        fillRect(x * CELL, HUD_H, 1, ROWS * CELL, COLOR_GRID);
    }
    for (let y = 1; y < ROWS; y++) {
        fillRect(0, HUD_H + y * CELL, WIDTH, 1, COLOR_GRID);
    }
    fillRect(0, HUD_H, WIDTH, 2, COLOR_WALL);
    fillRect(0, HEIGHT - 2, WIDTH, 2, COLOR_WALL);
    fillRect(0, HUD_H, 2, ROWS * CELL, COLOR_WALL);
    fillRect(WIDTH - 2, HUD_H, 2, ROWS * CELL, COLOR_WALL);

    // HUD.
    fillRect(0, 0, WIDTH, HUD_H - 2, COLOR_HUD);
    drawText('SCORE', 10, 11, 2, COLOR_DIM);
    drawText(String(score).padStart(3, '0'), 10 + textWidth('SCORE', 2) + 12, 11, 2, COLOR_TEXT);
    drawText('SNAKE', WIDTH - textWidth('SNAKE', 2) - 10, 11, 2, COLOR_DIM);

    // Food.
    if (food) {
        const px = food.x * CELL;
        const py = HUD_H + food.y * CELL;

        fillRect(px + 3, py + 3, CELL - 6, CELL - 6, COLOR_FOOD);
        fillRect(px + 6, py + 6, CELL - 12, CELL - 12, 0xffffb0b0);
    }

    // Snake, tail to head so the head wins.
    for (let i = snake.length - 1; i >= 1; i--) {
        drawCell(snake[i].x, snake[i].y, COLOR_SNAKE);
    }
    drawCell(snake[0].x, snake[0].y, COLOR_HEAD, 1);

    if (gameOver) {
        fillRect(0, HUD_H, WIDTH, ROWS * CELL, COLOR_OVER);
        drawTextCentered('GAME OVER', HUD_H + 70, 5, COLOR_FOOD);
        const line = `SCORE ${String(score).padStart(3, '0')}`;

        drawTextCentered(line, HUD_H + 160, 3, COLOR_TEXT);
        drawTextCentered('PRESS ENTER', HUD_H + 260, 2, COLOR_DIM);
    } else if (!started) {
        fillRect(0, HUD_H, WIDTH, ROWS * CELL, COLOR_OVER);
        drawTextCentered('SNAKE', HUD_H + 100, 5, COLOR_HEAD);
        drawTextCentered('PRESS ARROW', HUD_H + 220, 2, COLOR_DIM);
    } else if (paused) {
        fillRect(0, HUD_H, WIDTH, ROWS * CELL, COLOR_OVER);
        drawTextCentered('PAUSED', HUD_H + 160, 4, COLOR_TEXT);
    }

    xwin.present();
}

function handleKey(key) {
    if (key === -2) {
        return false;
    }
    if (gameOver) {
        if (key === 13 || key === 32) {
            reset();
            draw();
        }
        return true;
    }
    if (key === 112) { // 'p'
        paused = !paused;
        draw();
        return true;
    }
    if (paused) {
        return true;
    }

    const d = ARROW_KEYS[key];
    if (!d) {
        return true;
    }
    if (d.x === -dir.x && d.y === -dir.y) {
        return true;
    }
    if (!started) {
        started = true;
        last = Date.now();
        acc = 0;
        draw();
    }
    nextDir = d;
    return true;
}

xwin.open(WIDTH, HEIGHT, 'Snake - txiki.js');
xwin.focus();
setTimeout(() => xwin.focus(), 300);
reset();
draw();

setInterval(() => {
    for (;;) {
        const key = xwin.poll();

        if (key === -1) {
            break;
        }
        if (key === -2) {
            tjs.exit(0);
        }
        handleKey(key);
    }

    const now = Date.now();
    if (gameOver || paused || !started) {
        last = now;
        return;
    }

    acc += now - last;
    last = now;

    let moved = false;
    while (acc >= tickMs && !gameOver) {
        acc -= tickMs;
        step();
        moved = true;
    }
    if (moved) {
        draw();
    }
}, 33);
