/*
 * Compile-time configuration for the netless txiki.js build.
 *
 * TJS__PLATFORM is normally supplied by txiki's CMake
 * (target_compile_definitions(tjs PRIVATE TJS__PLATFORM="...")).  Defining it
 * here avoids fragile shell quoting in the Makefile.
 */
#ifndef TJS_EWOKOS_CONFIG_H
#define TJS_EWOKOS_CONFIG_H

#ifndef TJS__PLATFORM
#define TJS__PLATFORM "ewokos"
#endif

#endif /* TJS_EWOKOS_CONFIG_H */
