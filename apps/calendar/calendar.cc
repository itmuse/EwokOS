/* Calendar — a warm glassmorphism dashboard in the spirit of the Controlly
   reference: a translucent frosted-glass window (the WM's ws_blur frosts the
   real backdrop behind the client area) carrying rounded glass cards, circular
   glass nav buttons and toggle switches.

   Built entirely on the widget++ framework: a WidgetWin + alpha RootWidget, a
   FIXED-layout Container dashboard, GlassCard containers, Label-derived text,
   RoundButton-derived nav controls and framework SwitchButtons. The day grid is
   a custom Widget (the framework's extension point, like List/Grid). */
#include <Widget/WidgetWin.h>
#include <Widget/WidgetX.h>
#include <Widget/Container.h>
#include <Widget/Label.h>
#include <Widget/RoundButton.h>
#include <Widget/SwitchButton.h>
#include <x++/X.h>
#include <graph/graph.h>
#include <graph/graph_ex.h>
#include <font/font.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

using namespace Ewok;

/* ---- warm glass palette ------------------------------------------------- */
static const uint32_t WINDOW_BASE = 0x88000000; // fixed window scrim (~53% black)
static const uint32_t PANEL_FILL  = 0x26ffffff; // glass card body (~15% white)
static const uint32_t PANEL_RIM   = 0x33ffffff; // card edge highlight
static const uint32_t INK         = 0xffffffff; // primary text
static const uint32_t INK_SOFT    = 0xe6ffffff; // secondary text (~90%)
static const uint32_t INK_MUTE    = 0x99ffffff; // muted text (~60%)
static const uint32_t ACCENT      = 0xffff9a3d; // amber accent
static const uint32_t ACCENT_FILL = 0x55ff9a3d; // today cell wash
static const uint32_t CELL_FILL   = 0x14ffffff; // day cell glass (~8%)
static const uint32_t CELL_SEL    = 0x22ffffff; // selected cell glass
static const uint32_t WEEKEND_INK = 0xffffb066; // warm weekend text
static const uint32_t BTN_FILL    = 0x22ffffff; // glass button body
static const uint32_t BTN_DOWN    = 0x40ffffff; // pressed glass button
static const uint32_t BTN_RIM     = 0x40ffffff; // button edge highlight

static const char* MONTH_NAMES[] = {
	"January", "February", "March", "April", "May", "June",
	"July", "August", "September", "October", "November", "December"
};
static const char* WEEKDAY_NAMES[] = {
	"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"
};
static const char* WEEKDAY_FULL[] = {
	"Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"
};

/* ---- shared state ------------------------------------------------------- */
struct CalState;
typedef void (*CalChangedFn)(void* arg);
struct CalState {
	int year, month;        // displayed month
	int selDay;             // selected day within the displayed month
	int todayY, todayM, todayD;
	bool mondayFirst;
	bool highlightWeekends;
	CalChangedFn changed;   // invoked after any mutation to refresh the UI
	void* arg;
};

static inline void cal_notify(CalState* st) {
	if(st->changed != NULL)
		st->changed(st->arg);
}

/* ---- date helpers ------------------------------------------------------- */
static bool isLeapYear(int y) {
	return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
}
static int daysInMonth(int y, int m) {
	static const int d[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
	if(m == 2 && isLeapYear(y))
		return 29;
	return d[m - 1];
}
/* weekday of the 1st of the month, 0 = Sunday .. 6 = Saturday */
static int firstWeekday(int y, int m) {
	int yy = y, mm = m;
	if(mm < 3) { mm += 12; yy--; }
	int c = yy / 100, d = yy % 100;
	int w = (d + d/4 + c/4 - 2*c + 26*(mm+1)/10) % 7; // day = 1
	if(w < 0) w += 7;
	return w;
}
/* column (0..6) of a Sunday-based weekday under the current week-start rule */
static inline int weekdayCol(int wd, bool mondayFirst) {
	return mondayFirst ? (wd + 6) % 7 : wd;
}

/* ---- styled text (Label with size/colour/alignment control) ------------- */
class CalLabel: public Label {
	int sizeDelta;
	uint32_t color;
	int align;
protected:
	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) {
		font_t* font = theme->getFont();
		if(font == NULL)
			return;
		int sz = (int)theme->basic.fontSize + sizeDelta;
		if(sz < 6) sz = 6;
		graph_draw_text_font_align(g, r.x, r.y, r.w, r.h, label.c_str(),
				font, sz, color, align);
	}
public:
	CalLabel(const string& str = "", int delta = 0, uint32_t c = INK,
			int a = FONT_ALIGN_LEFT | FONT_ALIGN_V_CENTER):
			Label(str), sizeDelta(delta), color(c), align(a) { }
	void setStyle(int delta, uint32_t c, int a) {
		sizeDelta = delta; color = c; align = a; update();
	}
};

/* ---- glass card: a rounded translucent panel with rim + top sheen ------- */
class GlassCard: public Container {
protected:
	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) {
		int round = X::hidpiSize(16);
		graph_fill_round(g, r.x, r.y, r.w, r.h, round, PANEL_FILL);
		graph_round(g, r.x, r.y, r.w, r.h, round, 1, PANEL_RIM);
	}
public:
	GlassCard() { setType(FIXED); }
	void place(Widget* w, int x, int y, int ww, int hh) {
		w->setArea(x, y, ww, hh);
	}
};

/* ---- circular glass nav button (chevron) -------------------------------- */
class NavButton: public RoundButton {
	int dir; // -1 prev, +1 next
protected:
	void paintGlass(graph_t* g, const grect_t& r, bool down) {
		int d = r.w < r.h ? r.w : r.h;
		int cx = r.x + r.w/2, cy = r.y + r.h/2;
		int rad = d/2 - 1;
		graph_fill_circle(g, cx, cy, rad, down ? BTN_DOWN : BTN_FILL);
		graph_circle(g, cx, cy, rad, 1, BTN_RIM);
		/* chevron */
		int off = rad/2;
		int ax = cx - dir*off/2;
		int tipx = cx + dir*off/2;
		uint32_t c = INK;
		for(int t = 0; t < 2; t++) {
			graph_line(g, ax, cy-off+t, tipx, cy+t, c);
			graph_line(g, ax, cy+off-t, tipx, cy-t, c);
		}
	}
	void paintUp(graph_t* g, XTheme* theme, const grect_t& r) {
		(void)theme; paintGlass(g, r, false);
	}
	void paintDown(graph_t* g, XTheme* theme, const grect_t& r) {
		(void)theme; paintGlass(g, r, true);
	}
public:
	NavButton(int d): dir(d) {
		alpha = true;
		int s = X::hidpiSize(34);
		setRound(s/2, 1);
		fix(s, s);
	}
};

/* ---- pill glass "Today" button ------------------------------------------ */
class TodayButton: public RoundButton {
protected:
	void paintPill(graph_t* g, XTheme* theme, const grect_t& r, bool down) {
		int round = r.h/2;
		graph_fill_round(g, r.x, r.y, r.w, r.h, round, down ? BTN_DOWN : BTN_FILL);
		graph_round(g, r.x, r.y, r.w, r.h, round, 1, BTN_RIM);
		font_t* font = theme->getFont();
		if(font != NULL)
			graph_draw_text_font_align(g, r.x, r.y, r.w, r.h, "Today",
					font, theme->basic.fontSize, INK, FONT_ALIGN_CENTER);
	}
	void paintUp(graph_t* g, XTheme* theme, const grect_t& r) {
		paintPill(g, theme, r, false);
	}
	void paintDown(graph_t* g, XTheme* theme, const grect_t& r) {
		paintPill(g, theme, r, true);
	}
public:
	TodayButton() {
		alpha = true;
		int h = X::hidpiSize(34);
		setRound(h/2, 1);
		fix(X::hidpiSize(72), h);
	}
};

/* ---- glass toggle: framework SwitchButton with a white knob ------------- */
class GlassSwitch: public SwitchButton {
protected:
	void paintUp(graph_t* g, XTheme* theme, const grect_t& r) {
		paintTrack(g, theme, r, on ? onColor : BTN_FILL);
		paintKnob(g, theme, r, INK, false);
	}
	void paintDown(graph_t* g, XTheme* theme, const grect_t& r) {
		paintTrack(g, theme, r, on ? onColor : BTN_DOWN);
		paintKnob(g, theme, r, INK, true);
	}
public:
	GlassSwitch() { alpha = true; }
};

/* ---- day grid: weekday header + 6x7 glass cells ------------------------- */
class DayGrid: public Widget {
	CalState* st;
	int cellW, cellH, gridX, gridY, weekH;

	void layoutMetrics(const grect_t& r) {
		weekH = X::hidpiSize(28);
		gridX = r.x;
		gridY = r.y + weekH;
		cellW = r.w / 7;
		cellH = (r.h - weekH) / 6;
	}
protected:
	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) {
		font_t* font = theme->getFont();
		if(font == NULL)
			return;
		layoutMetrics(r);
		int fs = (int)theme->basic.fontSize;

		/* weekday header */
		for(int c = 0; c < 7; c++) {
			int wd = st->mondayFirst ? (c + 1) % 7 : c;
			bool weekend = (wd == 0 || wd == 6);
			uint32_t col = (weekend && st->highlightWeekends) ? WEEKEND_INK : INK_MUTE;
			int cx = gridX + c*cellW;
			graph_draw_text_font_align(g, cx, r.y, cellW, weekH,
					WEEKDAY_NAMES[wd], font, fs - X::hidpiSize(1), col, FONT_ALIGN_CENTER);
		}

		int first = weekdayCol(firstWeekday(st->year, st->month), st->mondayFirst);
		int dim = daysInMonth(st->year, st->month);
		int prevDim = daysInMonth(st->month == 1 ? st->year-1 : st->year,
				st->month == 1 ? 12 : st->month-1);
		int m = X::hidpiSize(3);
		int round = X::hidpiSize(9);

		for(int row = 0; row < 6; row++) {
			for(int c = 0; c < 7; c++) {
				int idx = row*7 + c;
				int dayNum; bool cur = false, today = false;
				if(idx < first) {
					dayNum = prevDim - first + 1 + idx;
				} else if(idx < first + dim) {
					dayNum = idx - first + 1;
					cur = true;
					today = (dayNum == st->todayD && st->month == st->todayM
							&& st->year == st->todayY);
				} else {
					dayNum = idx - first - dim + 1;
				}
				bool selected = cur && (dayNum == st->selDay);
				int wd = st->mondayFirst ? (c + 1) % 7 : c;
				bool weekend = (wd == 0 || wd == 6);

				int cx = gridX + c*cellW + m;
				int cy = gridY + row*cellH + m;
				int cw = cellW - 2*m;
				int ch = cellH - 2*m;
				if(cw <= 0 || ch <= 0)
					continue;

				if(today) {
					graph_fill_round(g, cx, cy, cw, ch, round, ACCENT_FILL);
					graph_round(g, cx, cy, cw, ch, round, 1, ACCENT);
				} else if(selected) {
					graph_fill_round(g, cx, cy, cw, ch, round, CELL_SEL);
					graph_round(g, cx, cy, cw, ch, round, 2, ACCENT);
				} else {
					graph_fill_round(g, cx, cy, cw, ch, round, CELL_FILL);
				}

				uint32_t col;
				if(today) col = INK;
				else if(!cur) col = INK_MUTE;
				else if(weekend && st->highlightWeekends) col = WEEKEND_INK;
				else col = INK_SOFT;

				char buf[16];
				snprintf(buf, sizeof(buf), "%d", dayNum);
				graph_draw_text_font_align(g, cx, cy, cw, ch, buf, font,
						fs + X::hidpiSize(1), col, FONT_ALIGN_CENTER);
			}
		}
	}

	bool onMouse(xevent_t* ev) {
		if(ev->type != XEVT_MOUSE || ev->state != MOUSE_STATE_CLICK)
			return false;
		gpos_t p = getInsidePos(ev->value.mouse.x, ev->value.mouse.y);
		grect_t r = getRootArea();
		layoutMetrics(r);
		if(p.y < weekH || cellW <= 0 || cellH <= 0)
			return false;
		int c = (p.x - (gridX - r.x)) / cellW;
		int row = (p.y - weekH) / cellH;
		if(c < 0 || c > 6 || row < 0 || row > 5)
			return false;
		int idx = row*7 + c;
		int first = weekdayCol(firstWeekday(st->year, st->month), st->mondayFirst);
		int dim = daysInMonth(st->year, st->month);
		if(idx < first) {
			// previous month
			if(--st->month < 1) { st->month = 12; st->year--; }
			st->selDay = daysInMonth(st->year, st->month) - first + 1 + idx;
		} else if(idx < first + dim) {
			st->selDay = idx - first + 1;
		} else {
			// next month
			st->selDay = idx - first - dim + 1;
			if(++st->month > 12) { st->month = 1; st->year++; }
		}
		cal_notify(st);
		return true;
	}
public:
	DayGrid(CalState* s): st(s) { alpha = true; }
};

/* ---- month card: glass panel wrapping the day grid ---------------------- */
class MonthCard: public GlassCard {
	DayGrid* grid;
protected:
	void onLayout() {
		int pad = X::hidpiSize(16);
		place(grid, pad, pad, area.w - 2*pad, area.h - 2*pad);
	}
public:
	MonthCard(CalState* st) {
		grid = new DayGrid(st);
		add(grid);
	}
};

/* ---- detail card: selected date + preference toggles -------------------- */
class DetailCard: public GlassCard {
	CalLabel* caption;
	CalLabel* bigDay;
	CalLabel* weekday;
	CalLabel* monthYear;
	CalLabel* mondayLabel;
	CalLabel* weekendLabel;
	GlassSwitch* mondaySwitch;
	GlassSwitch* weekendSwitch;
	int dividerY;

	static void onMonday(SwitchButton* wd, bool on, void* arg) {
		(void)wd;
		CalState* st = (CalState*)arg;
		st->mondayFirst = on;
		cal_notify(st);
	}
	static void onWeekend(SwitchButton* wd, bool on, void* arg) {
		(void)wd;
		CalState* st = (CalState*)arg;
		st->highlightWeekends = on;
		cal_notify(st);
	}
protected:
	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) {
		GlassCard::onRepaint(g, theme, r);
		/* divider above the preferences */
		int pad = X::hidpiSize(16);
		int dy = r.y + dividerY;
		graph_line(g, r.x+pad, dy, r.x+r.w-pad, dy, PANEL_RIM);
	}
	void onLayout() {
		int pad = X::hidpiSize(16);
		int w = area.w - 2*pad;
		/* first row shares the month card's weekday-header band (same top
		   offset + row height) so SELECTED lines up with Sun..Sat */
		int y = pad;
		place(caption, pad, y, w, X::hidpiSize(28)); y += X::hidpiSize(30);
		place(bigDay, pad, y, w, X::hidpiSize(64)); y += X::hidpiSize(66);
		place(weekday, pad, y, w, X::hidpiSize(22)); y += X::hidpiSize(24);
		place(monthYear, pad, y, w, X::hidpiSize(20)); y += X::hidpiSize(36);

		dividerY = y - X::hidpiSize(8);
		int sw = X::hidpiSize(44), sh = X::hidpiSize(24);
		int rowH = X::hidpiSize(34);
		place(mondayLabel, pad, y, w - sw - X::hidpiSize(8), rowH);
		place(mondaySwitch, area.w - pad - sw, y + (rowH-sh)/2, sw, sh);
		y += rowH + X::hidpiSize(6);
		place(weekendLabel, pad, y, w - sw - X::hidpiSize(8), rowH);
		place(weekendSwitch, area.w - pad - sw, y + (rowH-sh)/2, sw, sh);
	}
public:
	DetailCard(CalState* st) {
		dividerY = X::hidpiSize(158);
		caption = new CalLabel("SELECTED", -X::hidpiSize(2), INK_MUTE,
				FONT_ALIGN_LEFT | FONT_ALIGN_V_CENTER);
		bigDay = new CalLabel("", X::hidpiSize(34), ACCENT,
				FONT_ALIGN_LEFT | FONT_ALIGN_V_CENTER);
		weekday = new CalLabel("", X::hidpiSize(4), INK,
				FONT_ALIGN_LEFT | FONT_ALIGN_V_CENTER);
		monthYear = new CalLabel("", 0, INK_SOFT,
				FONT_ALIGN_LEFT | FONT_ALIGN_V_CENTER);
		mondayLabel = new CalLabel("Week starts Monday", -X::hidpiSize(1), INK_SOFT,
				FONT_ALIGN_LEFT | FONT_ALIGN_V_CENTER);
		weekendLabel = new CalLabel("Highlight weekends", -X::hidpiSize(1), INK_SOFT,
				FONT_ALIGN_LEFT | FONT_ALIGN_V_CENTER);
		mondaySwitch = new GlassSwitch();
		mondaySwitch->setOnColor(ACCENT);
		mondaySwitch->setOn(st->mondayFirst);
		mondaySwitch->setSwitchFunc(onMonday, st);
		weekendSwitch = new GlassSwitch();
		weekendSwitch->setOnColor(ACCENT);
		weekendSwitch->setOn(st->highlightWeekends);
		weekendSwitch->setSwitchFunc(onWeekend, st);

		add(caption); add(bigDay); add(weekday); add(monthYear);
		add(mondayLabel); add(mondaySwitch);
		add(weekendLabel); add(weekendSwitch);
	}
	void sync(CalState* st) {
		char buf[64];
		snprintf(buf, sizeof(buf), "%d", st->selDay);
		bigDay->setLabel(buf);
		int wd = firstWeekday(st->year, st->month);
		// weekday of the selected day
		int selWd = (wd + (st->selDay - 1)) % 7;
		weekday->setLabel(WEEKDAY_FULL[selWd]);
		snprintf(buf, sizeof(buf), "%s %d", MONTH_NAMES[st->month-1], st->year);
		monthYear->setLabel(buf);
	}
};

/* ---- dashboard: header + cards, owns the state -------------------------- */
class CalDashboard: public Container {
	CalState st;
	CalLabel* title;
	CalLabel* monthLabel;
	NavButton* prev;
	NavButton* next;
	TodayButton* todayBtn;
	MonthCard* monthCard;
	DetailCard* detail;
	uint32_t lastDateCheck;

	void syncAll() {
		char buf[64];
		snprintf(buf, sizeof(buf), "%s %d", MONTH_NAMES[st.month-1], st.year);
		if(monthLabel != NULL)
			monthLabel->setLabel(buf);
		if(detail != NULL)
			detail->sync(&st);
		RootWidget* root = getRoot();
		if(root != NULL)
			root->update();
	}
	static void onChanged(void* arg) {
		((CalDashboard*)arg)->syncAll();
	}
	static void onPrev(Widget* wd, xevent_t* ev, void* arg) {
		(void)wd;
		if(ev->type != XEVT_MOUSE || ev->state != MOUSE_STATE_CLICK)
			return;
		CalDashboard* d = (CalDashboard*)arg;
		if(--d->st.month < 1) { d->st.month = 12; d->st.year--; }
		d->clampSel();
		cal_notify(&d->st);
	}
	static void onNext(Widget* wd, xevent_t* ev, void* arg) {
		(void)wd;
		if(ev->type != XEVT_MOUSE || ev->state != MOUSE_STATE_CLICK)
			return;
		CalDashboard* d = (CalDashboard*)arg;
		if(++d->st.month > 12) { d->st.month = 1; d->st.year++; }
		d->clampSel();
		cal_notify(&d->st);
	}
	static void onToday(Widget* wd, xevent_t* ev, void* arg) {
		(void)wd;
		if(ev->type != XEVT_MOUSE || ev->state != MOUSE_STATE_CLICK)
			return;
		CalDashboard* d = (CalDashboard*)arg;
		d->st.year = d->st.todayY;
		d->st.month = d->st.todayM;
		d->st.selDay = d->st.todayD;
		cal_notify(&d->st);
	}
	void clampSel() {
		int dim = daysInMonth(st.year, st.month);
		if(st.selDay > dim) st.selDay = dim;
		if(st.selDay < 1) st.selDay = 1;
	}
protected:
	void onLayout() {
		if(area.w <= 0 || area.h <= 0)
			return;
		int p = X::hidpiSize(16);
		int headerH = X::hidpiSize(40);
		int gap = X::hidpiSize(12);
		int detailW = X::hidpiSize(210);
		int navS = X::hidpiSize(34);

		/* header: title + month on the left, nav cluster on the right */
		title->setArea(p, p, X::hidpiSize(120), headerH);
		int todayW = X::hidpiSize(72);
		int clusterW = todayW + gap + navS + X::hidpiSize(6) + navS;
		int cx = area.w - p - clusterW;
		todayBtn->setArea(cx, p + (headerH-navS)/2, todayW, navS);
		cx += todayW + gap;
		prev->setArea(cx, p + (headerH-navS)/2, navS, navS);
		cx += navS + X::hidpiSize(6);
		next->setArea(cx, p + (headerH-navS)/2, navS, navS);
		monthLabel->setArea(p + X::hidpiSize(128), p,
				area.w - 2*p - clusterW - X::hidpiSize(136), headerH);

		/* body: month card + detail card */
		int bodyY = p + headerH + gap;
		int bodyH = area.h - bodyY - p;
		if(bodyH < X::hidpiSize(120)) bodyH = X::hidpiSize(120);
		int monthW = area.w - 2*p - detailW - gap;
		monthCard->setArea(p, bodyY, monthW, bodyH);
		detail->setArea(area.w - p - detailW, bodyY, detailW, bodyH);
	}

	void onTimer(uint32_t timerFPS, uint32_t timerSteps) {
		(void)timerFPS; (void)timerSteps;
		/* refresh the "today" marker once a second (catches midnight) */
		time_t now = time(NULL);
		if((uint32_t)now == lastDateCheck)
			return;
		lastDateCheck = (uint32_t)now;
		struct tm ti;
		localtime_r(&now, &ti);
		int y = ti.tm_year + 1900, m = ti.tm_mon + 1, d = ti.tm_mday;
		if(y != st.todayY || m != st.todayM || d != st.todayD) {
			st.todayY = y; st.todayM = m; st.todayD = d;
			/* the guest clock boots at the epoch (1970) and is set later;
			   while the display is still parked there, follow the real date
			   so the calendar lands on today once the clock syncs. */
			if(st.year == 1970 && y != 1970) {
				st.year = y; st.month = m; st.selDay = d;
			}
			cal_notify(&st);
		}
	}
public:
	CalDashboard() {
		memset(&st, 0, sizeof(st));
		time_t now = time(NULL);
		struct tm ti;
		localtime_r(&now, &ti);
		st.todayY = st.year = ti.tm_year + 1900;
		st.todayM = st.month = ti.tm_mon + 1;
		st.todayD = st.selDay = ti.tm_mday;
		st.mondayFirst = false;
		st.highlightWeekends = true;
		st.changed = onChanged;
		st.arg = this;
		lastDateCheck = 0;

		setType(FIXED);
		title = new CalLabel("Calendar", X::hidpiSize(8), INK,
				FONT_ALIGN_LEFT | FONT_ALIGN_V_CENTER);
		monthLabel = new CalLabel("", X::hidpiSize(3), INK_SOFT,
				FONT_ALIGN_LEFT | FONT_ALIGN_V_CENTER);
		prev = new NavButton(-1);
		next = new NavButton(+1);
		todayBtn = new TodayButton();
		prev->setEventFunc(onPrev, this);
		next->setEventFunc(onNext, this);
		todayBtn->setEventFunc(onToday, this);
		monthCard = new MonthCard(&st);
		detail = new DetailCard(&st);

		add(title); add(monthLabel);
		add(todayBtn); add(prev); add(next);
		add(monthCard); add(detail);
		syncAll();
	}
};

/* ---- transparent root: never paints a theme background ------------------ */
class GlassRoot: public RootWidget {
protected:
	void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) {
		(void)theme;
		/* fixed translucent black base, independent of the active theme;
		   its alpha keeps the window in alpha mode so the WM frost shows
		   through the scrim. */
		graph_fill_rect(g, r.x, r.y, r.w, r.h, WINDOW_BASE);
	}
public:
	GlassRoot() { setAlpha(true); }
};

/* ---- entry point -------------------------------------------------------- */
int main(int argc, char** argv) {
	(void)argc; (void)argv;
	X x;
	WidgetWin win;
	XTheme* theme = win.getTheme();
	theme->basic.bgColor = WINDOW_BASE; // matches the fixed scrim the root paints
	theme->basic.fgColor = INK;
	theme->basic.selectBGColor = ACCENT_FILL;
	theme->basic.selectColor = INK;

	GlassRoot* root = new GlassRoot();
	root->setAlpha(true);
	win.setRoot(root);
	/* OVERLAP fills the single dashboard child with the whole client area;
	   FIXED would leave it 0x0 (RootWidget::onLayout is empty) and nothing
	   but the fix()-sized buttons would draw. */
	root->setType(Container::OVERLAP);

	CalDashboard* dash = new CalDashboard();
	root->add(dash);

	grect_t wr;
	wr.x = 160; wr.y = 90;
	wr.w = X::hidpiSize(620);
	wr.h = X::hidpiSize(440);
	if(!win.open(&x, -1, wr, "Calendar", XWIN_STYLE_NO_RESIZE)) {
		fprintf(stderr, "calendar: cannot open window\n");
		return 1;
	}
	win.setTimer(1);
	widgetXRun(&x, &win);
	return 0;
}