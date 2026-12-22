#include "himax_protocol.h"

#include <string.h>

/* Single-threaded: the daemon, the diagnostic tool and the host tests all
 * drive one IC at a time.  Keeping the transfer buffers static avoids a
 * 10 KiB stack frame in a 4 KiB-ish EwokOS thread. */
static uint8_t _tx[HIMAX_XFER_MAX];
static uint8_t _rx[HIMAX_XFER_MAX];

static void wait_ms(himax_dev_t* dev, unsigned ms) {
    if (dev->delay_us)
        dev->delay_us(dev->hw_ctx, ms * 1000U);
}

static void pin_reset(himax_dev_t* dev) {
    /* reset-gpios is active low: assert for 20 ms, then release for 50 ms. */
    if (!dev->reset)
        return;
    dev->reset(dev->hw_ctx, true);
    wait_ms(dev, 20);
    dev->reset(dev->hw_ctx, false);
    wait_ms(dev, 50);
}

static uint32_t le32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
            ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* [0xf3][cmd][dummy] then payload; retried like the Linux driver. */
static int bus_read(himax_dev_t* dev, uint8_t cmd, uint8_t* buf, size_t len) {
    size_t total = HIMAX_BUS_R_HLEN + len;
    int ret = -1;

    if (total > sizeof(_tx) || !dev->bus.xfer) {
        dev->stage = "spi-read-bounds";
        return -1;
    }
    memset(_tx, 0, total);
    _tx[0] = HIMAX_SPI_FUNCTION_READ;
    _tx[1] = cmd;
    for (unsigned i = 0; i < HIMAX_BUS_RETRY; i++) {
        if (dev->bus.xfer(dev->bus.ctx, _tx, _rx, total) == 0) {
            ret = 0;
            break;
        }
    }
    if (ret != 0) {
        dev->bus_errors++;
        dev->stage = "spi-read-failed";
        return -1;
    }
    memcpy(buf, _rx + HIMAX_BUS_R_HLEN, len);
    return 0;
}

/* [0xf2][cmd] then optional four address bytes, then the payload. */
static int bus_write(himax_dev_t* dev, uint8_t cmd, const uint8_t* addr,
        const uint8_t* data, size_t len) {
    size_t total = HIMAX_BUS_W_HLEN + (addr ? 4U : 0U) + len;
    size_t pos = HIMAX_BUS_W_HLEN;

    if (total > sizeof(_tx) || !dev->bus.xfer) {
        dev->stage = "spi-write-bounds";
        return -1;
    }
    memset(_tx, 0, total);
    _tx[0] = HIMAX_SPI_FUNCTION_WRITE;
    _tx[1] = cmd;
    if (addr) {
        memcpy(_tx + pos, addr, 4);
        pos += 4;
    }
    if (len) {
        if (!data) {
            dev->stage = "spi-write-no-data";
            return -1;
        }
        memcpy(_tx + pos, data, len);
    }
    if (dev->bus.xfer(dev->bus.ctx, _tx, NULL, total) != 0) {
        dev->bus_errors++;
        dev->stage = "spi-write-failed";
        return -1;
    }
    return 0;
}

/* CONTI selects streaming access; INCR4 auto-increments the address every
 * four bytes.  The trailing restore call mirrors the Linux driver exactly. */
static int set_burst_mode(himax_dev_t* dev, bool auto_add4) {
    uint8_t conti = HIMAX_AHB_CMD_CONTI;
    uint8_t incr4 = HIMAX_AHB_CMD_INCR4;

    if (auto_add4)
        incr4 |= HIMAX_AHB_CMD_INCR4_ADD4;
    if (bus_write(dev, HIMAX_AHB_ADDR_CONTI, NULL, &conti, 1) != 0)
        return -1;
    return bus_write(dev, HIMAX_AHB_ADDR_INCR4, NULL, &incr4, 1);
}

int himax_reg_write(himax_dev_t* dev, uint32_t addr, const uint8_t* data,
        size_t len) {
    uint8_t target[4];
    int ret;

    target[0] = (uint8_t)addr;
    target[1] = (uint8_t)(addr >> 8);
    target[2] = (uint8_t)(addr >> 16);
    target[3] = (uint8_t)(addr >> 24);

    if (set_burst_mode(dev, len > 4) != 0)
        return -1;
    ret = bus_write(dev, HIMAX_AHB_ADDR_BYTE_0, target, data, len);
    if (set_burst_mode(dev, len <= 4) != 0)
        return -1;
    return ret;
}

int himax_reg_read(himax_dev_t* dev, uint32_t addr, uint8_t* buf, size_t len) {
    uint8_t target[4];
    uint8_t direction = HIMAX_AHB_CMD_DIRECTION_READ;
    int ret;

    target[0] = (uint8_t)addr;
    target[1] = (uint8_t)(addr >> 8);
    target[2] = (uint8_t)(addr >> 16);
    target[3] = (uint8_t)(addr >> 24);

    if (set_burst_mode(dev, len > 4) != 0)
        return -1;
    if (bus_write(dev, HIMAX_AHB_ADDR_BYTE_0, target, NULL, 0) != 0)
        return -1;
    if (bus_write(dev, HIMAX_AHB_ADDR_DIRECTION, NULL, &direction, 1) != 0)
        return -1;
    dev->stage = "reg-read-data";
    ret = bus_read(dev, HIMAX_AHB_ADDR_RDATA_BYTE_0, buf, len);
    if (set_burst_mode(dev, len <= 4) != 0)
        return -1;
    return ret;
}

/* The IC may be asleep; wake the bus, then confirm both burst registers. */
int himax_interface_on(himax_dev_t* dev) {
    uint8_t wake[4];
    uint8_t conti, incr4;

    dev->stage = "interface-wake";
    if (bus_read(dev, HIMAX_AHB_ADDR_RDATA_BYTE_0, wake, 4) != 0)
        return -1;
    for (unsigned i = 0; i < 10; i++) {
        dev->stage = "interface-burst-mode";
        if (set_burst_mode(dev, false) != 0)
            return -1;
        dev->stage = "interface-conti-check";
        if (bus_read(dev, HIMAX_AHB_ADDR_CONTI, &conti, 1) != 0)
            return -1;
        dev->stage = "interface-incr4-check";
        if (bus_read(dev, HIMAX_AHB_ADDR_INCR4, &incr4, 1) != 0)
            return -1;
        if (conti == HIMAX_AHB_CMD_CONTI && incr4 == HIMAX_AHB_CMD_INCR4)
            return 0;
        wait_ms(dev, 1);
    }
    dev->stage = "interface-no-response";
    return -1;
}

int himax_leave_safe_mode(himax_dev_t* dev) {
    uint8_t data[4] = { 0, 0, 0, 0 };
    const uint8_t sw_reset[4] = { HIMAX_FW_STATE_RE_INIT, 0, 0, 0 };
    const uint8_t leave[2] = {
        (uint8_t)(HIMAX_AHB_CMD_LEAVE_SAFE_MODE & 0xffU),
        (uint8_t)((HIMAX_AHB_CMD_LEAVE_SAFE_MODE >> 8) & 0xffU) };

    dev->stage = "leave-safe-reset";
    if (himax_reg_write(dev, HIMAX_REG_FW_CTRL, sw_reset, 4) != 0)
        return -1;
    wait_ms(dev, 10);
    dev->stage = "leave-safe-write";
    if (bus_write(dev, HIMAX_AHB_ADDR_PSW_LB, NULL, leave, 2) != 0)
        return -1;
    wait_ms(dev, 20);
    dev->stage = "leave-safe-status";
    if (himax_reg_read(dev, HIMAX_REG_FW_STATUS, data, 4) != 0)
        return -1;
    dev->stage = (data[0] == HIMAX_FW_STATE_SAFE_MODE) ?
            "leave-safe-still" : "leave-safe-ok";
    return (data[0] == HIMAX_FW_STATE_SAFE_MODE) ? -1 : 0;
}

int himax_sense_off(himax_dev_t* dev, bool check_fw) {
    uint8_t data[4] = { 0, 0, 0, 0 };
    const uint8_t go_safe_mode[4] = { HIMAX_FW_STATE_GO_SAFEMODE, 0, 0, 0 };

    if (check_fw) {
        for (unsigned i = 0; i < 35; i++) {
            if (i == 0 || (data[0] != HIMAX_FW_STATE_GO_SAFEMODE &&
                    data[0] != HIMAX_FW_STATE_RE_INIT &&
                    data[0] != HIMAX_FW_STATE_IN_SAFEMODE)) {
                dev->stage = "sense-off-stop-fw";
                if (himax_reg_write(dev, HIMAX_REG_FW_CTRL,
                        go_safe_mode, 4) != 0)
                    return -1;
            }
            wait_ms(dev, 10);
            dev->stage = "sense-off-fw-status";
            if (himax_reg_read(dev, HIMAX_REG_FW_STATUS, data, 4) != 0)
                return -1;
            if (data[0] != HIMAX_FW_STATE_RUNNING)
                break;
            dev->stage = "sense-off-fw-ctrl";
            if (himax_reg_read(dev, HIMAX_REG_FW_CTRL, data, 4) != 0)
                return -1;
            if (data[0] == HIMAX_FW_STATE_IN_SAFEMODE)
                break;
        }
    }

    for (unsigned i = 0; i < 5; i++) {
        uint8_t password[2];
        password[0] = (uint8_t)(HIMAX_SAFE_MODE_PASSWORD & 0xffU);
        password[1] = (uint8_t)(HIMAX_SAFE_MODE_PASSWORD >> 8);
        dev->stage = "sense-off-enter-safe-mode";
        if (bus_write(dev, HIMAX_AHB_ADDR_PSW_LB, NULL, password, 2) != 0)
            return -1;
        dev->stage = "sense-off-safe-mode-status";
        if (himax_reg_read(dev, HIMAX_REG_FW_STATUS, data, 4) != 0)
            return -1;
        if (data[0] == HIMAX_FW_STATE_SAFE_MODE) {
            dev->stage = "sense-off-safe-mode";
            return 0;
        }
        wait_ms(dev, 10);
        pin_reset(dev);
    }
    dev->stage = "sense-off-failed";
    return -1;
}

int himax_sense_on(himax_dev_t* dev, bool software_reset) {
    const uint8_t re_init[4] = { 0, 0, 0, 0 };

    dev->stage = "sense-on-interface";
    if (himax_interface_on(dev) != 0)
        return -1;
    dev->stage = "sense-on-fw-reinit";
    if (himax_reg_write(dev, HIMAX_REG_FW_CTRL, re_init, 4) != 0)
        return -1;
    wait_ms(dev, 10);
    if (!software_reset) {
        pin_reset(dev);
    } else {
        const uint8_t leave[2] = { 0, 0 };
        dev->stage = "sense-on-leave-safe-mode";
        if (bus_write(dev, HIMAX_AHB_ADDR_PSW_LB, NULL, leave, 2) != 0)
            return -1;
    }
    return 0;
}

int himax_chip_detect(himax_dev_t* dev) {
    uint8_t data[4];

    dev->stage = "detect-reset";
    pin_reset(dev);
    dev->stage = "detect-interface";
    if (himax_interface_on(dev) != 0)
        return -1;
    dev->stage = "detect-sense-off";
    if (himax_sense_off(dev, false) != 0)
        return -1;

    for (unsigned i = 0; i < 5; i++) {
        dev->stage = "detect-ic-id";
        if (himax_reg_read(dev, HIMAX_REG_IC_ID, data, 4) != 0)
            return -1;
        dev->ic_id = le32(data) >> 8;
        if (dev->ic_id == HIMAX_IC_ID) {
            dev->stage = "detect-ok";
            return 0;
        }
    }
    dev->stage = "detect-wrong-ic";
    return -1;
}

int himax_disable_fw_reload(himax_dev_t* dev) {
    /* 0x9aa9: no flash; 0x5aa5: flash present, do not reload; 0: reload. */
    const uint8_t has_flash[4] = {
        (uint8_t)(HIMAX_FLASH_RELOAD_HAS_FLASH & 0xffU),
        (uint8_t)(HIMAX_FLASH_RELOAD_HAS_FLASH >> 8), 0, 0
    };

    dev->stage = "fw-reload-disable";
    return himax_reg_write(dev, HIMAX_DSRAM_FLASH_RELOAD, has_flash, 4);
}

static int assign_sorting_mode(himax_dev_t* dev, const uint8_t* value) {
    uint8_t readback[4];

    for (unsigned i = 0; i < 3; i++) {
        dev->stage = "init-sorting-write";
        if (himax_reg_write(dev, HIMAX_DSRAM_SORTING_MODE_EN, value, 4) != 0)
            return -1;
        wait_ms(dev, 1);
        dev->stage = "init-sorting-read";
        if (himax_reg_read(dev, HIMAX_DSRAM_SORTING_MODE_EN, readback, 4) != 0)
            return -1;
        if (memcmp(readback, value, 4) == 0)
            return 0;
    }
    dev->stage = "init-sorting-mismatch";
    return -1;
}

static int power_on_init_impl(himax_dev_t* dev, bool raw_output, bool wait_reload) {
    const uint8_t zero[4] = { 0, 0, 0, 0 };
    const uint8_t one[4] = { 1, 0, 0, 0 };
    const uint8_t raw_out[4] = { HIMAX_RAW_OUT_SELECT, 0, 0, 0 };
    uint8_t data[4];
    bool reloaded = false;

    dev->stage = "init-sorting-mode";
    if (assign_sorting_mode(dev, zero) != 0)
        return -1;
    dev->stage = "init-nframe";
    if (himax_reg_write(dev, HIMAX_DSRAM_SET_NFRAME, one, 4) != 0)
        return -1;
    dev->stage = "init-reload-status";
    if (himax_reg_write(dev, HIMAX_DSRAM_2ND_FLASH_RELOAD, zero, 4) != 0)
        return -1;
    /* Writing the reload word starts the flash re-load; the fast native SPI
     * transport then races past sense_on before the firmware is ready (the
     * slow GPIO bit-bang provided this settle implicitly).  Without it the IC
     * comes back answering registers but streaming an all-zero event stack. */
    wait_ms(dev, 2000);
    dev->stage = "init-sense-on";
    if (himax_sense_on(dev, false) != 0)
        return -1;

    /* Re-entrant: a device that already completed its fw reload reports DONE
     * immediately and must not be forced to wait for a new reload. */
    dev->stage = "init-reload-snapshot";
    if (himax_reg_read(dev, HIMAX_DSRAM_2ND_FLASH_RELOAD, data, 4) != 0)
        return -1;
    if (wait_reload && le32(data) == HIMAX_DSRAM_FW_RELOAD_DONE) {
        reloaded = true;
    } else if (wait_reload) {
        for (unsigned i = 0; i < 1200; i++) {
            dev->stage = "init-wait-fw-reload";
            if (himax_reg_read(dev, HIMAX_DSRAM_2ND_FLASH_RELOAD, data, 4) != 0)
                return -1;
            if (le32(data) == HIMAX_DSRAM_FW_RELOAD_DONE) {
                reloaded = true;
                break;
            }
            wait_ms(dev, 50);
        }
    }
    if (!wait_reload) {
        /* Flash-policy boards never raise the 2nd-flash reload word; proceed
         * once sensing is on and let frame reads validate the result. */
        dev->stage = "init-reload-skip";
    } else if (!reloaded) {
        dev->stage = "init-fw-reload-timeout";
        return -1;
    }
    if (raw_output) {
        dev->stage = "init-raw-out";
        if (himax_reg_write(dev, HIMAX_DSRAM_RAW_OUT_SEL, raw_out, 4) != 0)
            return -1;
    }
    dev->stage = "init-ready";
    return 0;
}

int himax_power_on_init(himax_dev_t* dev, bool raw_output) {
    return power_on_init_impl(dev, raw_output, true);
}

int himax_power_on_init_skip_reload(himax_dev_t* dev, bool raw_output) {
    return power_on_init_impl(dev, raw_output, false);
}

int himax_restart_scan(himax_dev_t* dev) {
    const uint8_t zero[4] = { 0, 0, 0, 0 };
    const uint8_t one[4] = { 1, 0, 0, 0 };
    const uint8_t raw_out[4] = { HIMAX_RAW_OUT_SELECT, 0, 0, 0 };
    uint8_t status[4];

    /* Do not enter SAFE_MODE on a streaming panel. Request a fresh scan
     * configuration, then reset with the SPI interface-select pin already
     * low. Reload settling belongs AFTER the reset, not before it. */
    if (himax_interface_on(dev) != 0 ||
            assign_sorting_mode(dev, zero) != 0 ||
            himax_reg_write(dev, HIMAX_DSRAM_SET_NFRAME, one, 4) != 0 ||
            himax_reg_write(dev, HIMAX_DSRAM_2ND_FLASH_RELOAD, zero, 4) != 0 ||
            himax_sense_on(dev, false) != 0)
        return -1;
    for (unsigned i = 0; i < 200; i++) {
        wait_ms(dev, 10);
        if (himax_reg_read(dev, HIMAX_DSRAM_2ND_FLASH_RELOAD, status, 4) != 0)
            return -1;
        if (le32(status) == HIMAX_DSRAM_FW_RELOAD_DONE)
            break;
    }
    /* Some board firmware never raises RELOAD_DONE. Do not treat register
     * writes alone as readiness: the caller checks the resulting frames. */
    if (himax_reg_write(dev, HIMAX_DSRAM_RAW_OUT_SEL, raw_out, 4) != 0 ||
            himax_reg_read(dev, HIMAX_DSRAM_RAW_OUT_SEL, status, 4) != 0)
        return -1;
    if (memcmp(status, raw_out, 4) != 0) {
        dev->stage = "restart-raw-out-mismatch";
        return -1;
    }
    wait_ms(dev, 50);
    dev->stage = "restart-check-frames";
    return 0;
}

int himax_probe(himax_dev_t* dev) {
    dev->ic_id = 0;
    dev->bus_errors = 0;
    if (himax_chip_detect(dev) != 0)
        return -1;
    if (himax_disable_fw_reload(dev) != 0)
        return -1;
    return himax_power_on_init(dev, true);
}

int himax_probe_events(himax_dev_t* dev) {
    dev->ic_id = 0;
    dev->bus_errors = 0;
    if (himax_chip_detect(dev) != 0)
        return -1;
    if (himax_disable_fw_reload(dev) != 0)
        return -1;
    return himax_power_on_init(dev, false);
}

uint16_t himax_frame_checksum_sum(const uint8_t* stream, size_t bytes) {
    uint32_t sum = 0;
    if (!stream || bytes < HIMAX_STREAM_HEADER_BYTES ||
            bytes > HIMAX_STREAM_BYTES || (bytes & 1U))
        return 1;
    for (size_t i = 2; i < bytes; i += 2)
        sum += (uint16_t)(stream[i] | ((uint16_t)stream[i + 1] << 8));
    return (uint16_t)sum;
}

bool himax_frame_checksum_valid(const uint8_t* stream, size_t bytes) {
    if (!stream || bytes < HIMAX_FRAME_READ_BYTES ||
            bytes > HIMAX_STREAM_BYTES || (bytes & 1U) ||
            (uint16_t)(stream[0] | ((uint16_t)stream[1] << 8)) != HIMAX_STREAM_MARKER)
        return false;
    /* A marker with an all-zero body is not a live report. */
    bool nonzero = false;
    for (size_t i = 2; i < bytes; i++)
        if (stream[i]) { nonzero = true; break; }
    return nonzero && himax_frame_checksum_sum(stream, bytes) == 0;
}

bool himax_frame_valid(const uint8_t* stream) {
    const uint16_t* grid;
    unsigned sane = 0;

    if (!himax_frame_checksum_valid(stream, HIMAX_REPORT_BYTES) &&
            !himax_frame_checksum_valid(stream, HIMAX_LEGACY_REPORT_BYTES))
        return false;
    grid = (const uint16_t*)(stream + HIMAX_STREAM_HEADER_BYTES);
    for (unsigned i = 0; i < HIMAX_PIXELS; i++) {
        if (grid[i] >= HIMAX_SANE_LOW && grid[i] <= HIMAX_SANE_HIGH)
            sane++;
    }
    return sane * 100U >= HIMAX_PIXELS * HIMAX_SANE_MIN_PERCENT;
}

static int read_report(himax_dev_t* dev, uint8_t* stream, size_t bytes) {
    memset(stream, 0, HIMAX_STREAM_BYTES);
    dev->stage = "frame-read";
    if (bus_read(dev, HIMAX_AHB_ADDR_EVENT_STACK, stream, bytes) != 0)
        return HIMAX_FRAME_BUS_ERROR;
    if ((uint16_t)(stream[0] | ((uint16_t)stream[1] << 8)) != HIMAX_STREAM_MARKER) {
        dev->stage = "frame-no-marker";
        return -1;
    }
    if (!himax_frame_checksum_valid(stream, bytes)) {
        dev->bad_checksums++;
        dev->stage = "frame-bad-checksum";
        return -1;
    }
    return 0;
}

int himax_read_frame(himax_dev_t* dev, uint8_t* stream) {
    if (!dev || !stream) return -1;
    if (dev->report_bytes != 0 && dev->report_bytes != HIMAX_REPORT_BYTES &&
            dev->report_bytes != HIMAX_LEGACY_REPORT_BYTES) {
        dev->stage = "frame-size-invalid";
        return -1;
    }
    size_t bytes = dev->report_bytes ? dev->report_bytes : HIMAX_REPORT_BYTES;
    int rc = read_report(dev, stream, bytes);
    /* Probe the legacy length only while the wire format is unknown. Once
     * selected, checksum failures are torn records, not a reason to change
     * the format or to reset a streaming panel. */
    if (rc != 0 && rc != HIMAX_FRAME_BUS_ERROR && dev->report_bytes == 0) {
        bytes = HIMAX_LEGACY_REPORT_BYTES;
        rc = read_report(dev, stream, bytes);
    }
    if (rc != 0) return rc;
    dev->report_bytes = bytes;
    dev->stage = "frame-ok";
    return 0;
}

int himax_read_frame_synced(himax_dev_t* dev, uint8_t* stream,
        size_t capacity, uint16_t* checksum_word) {
    if (!stream || capacity < HIMAX_STREAM_BYTES)
        return -1;
    int rc = himax_read_frame(dev, stream);
    if (rc != 0) return rc;
    if (checksum_word)
        *checksum_word = himax_frame_checksum_word(stream);
    return 0;
}
