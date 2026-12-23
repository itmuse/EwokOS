# MateBook Gaokun3 audio and DSP overlay

Run in `3rd/matebook` with the 8gen3 AArch64 SDK built:

```sh
make -f audio.mk audio
make -f audio.mk firmware GAOKUN3_SRC=/path/to/drivers/platform/Gaokun3
```

The first command links EwokOS's existing gaokun-snd port
(`system/drivers/soundd`, including AudioReach, LPASS, SoundWire and WSA)
and the ADSP and cDSP PAS utilities into the local `build/` overlay.
The kernel owns PAS, SMEM and GLINK. The shared 8gen3 startup profiles run
adspas synchronously before soundd. This overlay adds no startup commands.

The second command requires the local Huawei firmware package and its
licenses. It checks all twelve inputs against the supplied Gaokun3 snapshot,
then compares the original gaokun-snd ELF loader (adapted in firmware.c)
with the 8gen3 BSP loader on host RAM. This covers the 32 MiB load span,
BSS beyond EOF, preserved gaps, metadata size and a malformed segment.
It stages Huawei firmware at the primary EwokOS paths under
`build/etc/firmware/` and FastRPC files under `build/usr/lib/dsp/`.
Use the overlay only for Gaokun3 after installing the generic 8gen3 rootfs.
The shared TW220 files in the repository are unchanged. Keep both license
files with the binaries and review the supplied terms before distribution.

Neither target accesses the tablet. PAS authentication, speaker output and
NPU inference require device verification. QAIRT model/runtime libraries
are separate from the firmware package.
