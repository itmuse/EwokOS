# Private Gaokun3 maintenance. No touch, X, BT, GPU, sensor or lab autostart.
@export TZ=CST-8
@/bin/ipcserv /drivers/logd /dev/log
@/bin/ipcserv /drivers/piped /dev/pipe0
@/bin/ipcserv /drivers/nulld /dev/null
@/bin/ipcserv /drivers/matebook/powerd /dev/power0
@/bin/bgrun /sbin/sudod
@/bin/ipcserv /drivers/8gen3/wlan /dev/wl0 --start
@/bin/ipcserv /drivers/netd /dev/net0 /dev/wl0
@/bin/ipcserv /drivers/matebook/rtc /dev/time
@/bin/ipcserv /sbin/sessiond
@/bin/bgrun /sbin/sshd 22
@/bin/ipcserv /drivers/8gen3/hid_keybd /dev/keyb0 /dev/usb0
@/bin/ipcserv /drivers/displaymand
@/bin/ipcserv /drivers/8gen3/fbdisplayd -p /etc/gaokun3-landscape.json /dev/disp0
@/bin/ipcserv /drivers/fontd
@/bin/load_font
@/bin/ipcserv /drivers/consoled -i /dev/keyb0 /dev/console0
@set_stdio /dev/console0
@/bin/bgrun /bin/session -r -t /dev/console0
