#!/bin/sh
# Builds the Vargfell Hexagon cDSP library and its unit tests with upstream clang + ld.lld (no Qualcomm SDK),
# then runs the tests under qemu-hexagon (apt: clang lld qemu-user). Used by CI and for local checks.
#   npu/build.sh [OUT_DIR]        default OUT_DIR = build/npu
# Outputs: OUT_DIR/libvargfell_skel.so (ships in the APK as assets/npu/libvargfell_skel.so),
#          OUT_DIR/test_kernels (Hexagon Linux test binary), test log on stdout. Exit code != 0 on failure.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-build/npu}
mkdir -p "$OUT"
CC=${CC_HEXAGON:-clang}
LD=${LD_HEXAGON:-ld.lld}
QEMU=${QEMU_HEXAGON:-qemu-hexagon}
HVX="-mcpu=hexagonv73 -mhvx -mhvx-length=128b"
COMMON="-O2 -ffp-contract=off -ffreestanding -fno-builtin -Wall -Wextra"

echo "== skel (QuRT shared object, v73 HVX-128B)"
$CC --target=hexagon-unknown-none-elf $HVX $COMMON -fPIC -G0 -c "$HERE/skel.c" -o "$OUT/skel.o"
$LD -shared -T "$HERE/skel.lds" -soname libvargfell_skel.so --hash-style=sysv -o "$OUT/libvargfell_skel.so" "$OUT/skel.o"
ls -la "$OUT/libvargfell_skel.so"
# Exported entry point must be present; every undefined symbol must be weak (optional DSP runtime API).
readelf --dyn-syms -W "$OUT/libvargfell_skel.so" | tee "$OUT/skel.syms"
grep -Eq "FUNC +GLOBAL +DEFAULT +[0-9]+ vargfell_skel_handle_invoke" "$OUT/skel.syms" || { echo "entry point missing"; exit 1; }
if grep -E "GLOBAL +DEFAULT +UND" "$OUT/skel.syms"; then echo "strong undefined symbols above would make the DSP loader refuse the library"; exit 1; fi

echo "== kernel tests (Hexagon Linux, qemu-user)"
$CC --target=hexagon-unknown-linux-musl $HVX $COMMON -nostdlib -static -fuse-ld=lld -Wl,-e,_start \
  -DVGF_TEST_NO_QF16 -o "$OUT/test_kernels" "$HERE/test_kernels.c"
# the fp16 (qf16) path is compiled and linked too, so a codegen problem shows up here even though qemu can't run it
$CC --target=hexagon-unknown-linux-musl $HVX $COMMON -nostdlib -static -fuse-ld=lld -Wl,-e,_start \
  -o "$OUT/test_kernels_qf16" "$HERE/test_kernels.c"
# the same tests plus the threaded / mapped / doorbell / VTCM / expert paths against a simulated DSP runtime
# (npu/test_rt.h: Linux clone() threads stand in for qurt threads)
$CC --target=hexagon-unknown-linux-musl $HVX $COMMON -nostdlib -static -fuse-ld=lld -Wl,-e,_start \
  -DVGF_TEST_NO_QF16 -DVGF_TEST_RT -o "$OUT/test_rt" "$HERE/test_kernels.c"
if $QEMU -cpu help 2>/dev/null | grep -q v73; then CPU="-cpu v73"; else CPU=""; echo "(qemu has no v73 model; using its default CPU)"; fi
$QEMU $CPU "$OUT/test_kernels"
echo "== simulated-runtime tests"
$QEMU $CPU "$OUT/test_rt"
