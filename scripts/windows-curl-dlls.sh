#!/usr/bin/env bash
# Usage (Git Bash): bash scripts/windows-curl-dlls.sh OPAM_CYGWIN_DIR [--repair]
#
# Checks the known mingw64 curl ABI break (gh-ocannl-2613). Reads only GNU
# objdump -p's DLL import descriptors, named import rows and export name table
# for the libcurl -> libidn2 -> libintl chain. Other imports, ordinals,
# delay-load entries and DLL search paths are outside the probe.
#
# A healthy pair is silent. Only a confirmed missing DllMain admits --repair.
# Repair uses opam's existing Cygwin installer and signed mirror index to
# update libidn2 and its required dependencies in the supplied internal root.
# Run it with that root idle. A successful setup exit still needs a clean
# re-probe; installer or inspection errors stop setup for the operator.
set -u
export LC_ALL=C

die() {
  printf 'windows-curl-dlls: %s\n' "$*" >&2
  exit 2
}

case "$#:${2:-}" in
  1:|2:--repair) ;;
  *) die 'usage: windows-curl-dlls.sh OPAM_CYGWIN_DIR [--repair]' ;;
esac
[ -n "$1" ] || die 'expected the opam Cygwin directory'

cygwin_dir=$1
root=$cygwin_dir/root
bin=$root/usr/x86_64-w64-mingw32/sys-root/mingw/bin
objdump=$root/bin/x86_64-w64-mingw32-objdump.exe
cygpath_bin=cygpath
[ ! -x /usr/bin/cygpath ] || cygpath_bin=/usr/bin/cygpath

dump() {
  local native_dll
  [ -f "$bin/$1" ] || { printf 'windows-curl-dlls: missing %s\n' "$bin/$1" >&2; return 2; }
  native_dll=$("$cygpath_bin" -am "$bin/$1") || return 2
  "$objdump" -p "$native_dll" || { printf 'windows-curl-dlls: cannot inspect %s\n' "$bin/$1" >&2; return 2; }
}

imports() {
  local table
  table=$(dump "$1") || return 2
  awk -v dll="$2" -v name="${3:-}" '
    { sub(/\r$/, "") }
    $1 == "DLL" && $2 == "Name:" && NF == 3 {
      descriptors++
      in_dll = tolower($3) == dll
      if (in_dll) {
        in_target = name != ""
        if (!in_target) found = 1
      }
      next
    }
    !NF { in_dll = 0 }
    in_dll && $1 ~ /^[[:xdigit:]]+$/ {
      # The named row gained an Ordinal column in newer binutils.
      if ($2 ~ /^[[:xdigit:]]+$/ && (NF == 3 || (NF == 4 && $4 ~ /^[[:xdigit:]]+$/))) member = $3
      else if ($2 == "<none>" && $3 ~ /^[[:xdigit:]]+$/ && (NF == 4 || NF == 5)) member = $4
      else next
      named++
      if (member == name) found = 1
    }
    END {
      if (!descriptors || (in_target && !named)) exit 2
      exit !found
    }
  ' <<<"$table"
}

exports_dllmain() {
  local table
  table=$(dump libintl-8.dll) || return 2
  awk '
    { sub(/\r$/, "") }
    /^\[Ordinal\/Name Pointer\] Table([[:space:]]|$)/ { in_table = 1; next }
    !NF { in_table = 0 }
    in_table && /^[[:space:]]+\[[[:space:]]*[0-9]+\][[:space:]]/ {
      if (NF < 2 || $NF !~ /^[[:alnum:]_?@.$]+$/) next
      names++
      if ($NF == "DllMain") found = 1
    }
    END { if (!names) exit 2; exit !found }
  ' <<<"$table"
}

probe() {
  local status=0
  imports libcurl-4.dll libidn2-0.dll || status=$?
  case "$status" in
    1) return 0 ;;
    0) ;;
    *) return 2 ;;
  esac
  imports libidn2-0.dll libintl-8.dll DllMain || status=$?
  case "$status" in
    1) return 0 ;;
    0) ;;
    *) return 2 ;;
  esac
  exports_dllmain || status=$?
  if [ "$status" = 1 ]; then
    printf 'windows-curl-dlls: libidn2-0.dll imports DllMain from libintl-8.dll, which does not export it (libcurl-4.dll; %s)\n' "$bin" >&2
  fi
  return "$status"
}

[ -x "$objdump" ] || die "missing $objdump"
status=0
probe || status=$?
case "$status" in
  0) exit 0 ;;
  2) die "could not inspect the mingw64 curl import chain in $bin" ;;
esac
if [ "${2:-}" != --repair ]; then exit 1; fi

# A bare package request lets setup keep the installed version. Request the
# rebuilt release explicitly, without --upgrade-also, which also asks to
# update unrelated packages. Healthy roots never need this pin.
installer=$cygwin_dir/setup-x86_64.exe
[ -x "$installer" ] || die "missing $installer"
native_root=$("$cygpath_bin" -aw "$root") || die "cannot resolve $root"
native_cache=$("$cygpath_bin" -aw "$cygwin_dir/cache") || die "cannot resolve $cygwin_dir/cache"
printf 'windows-curl-dlls: updating mingw64-x86_64-libidn2 in %s\n' "$root"
MSYS2_ARG_CONV_EXCL='*' "$installer" --root "$native_root" --arch x86_64 \
  --quiet-mode noinput --no-admin --no-shortcuts --no-startmenu --no-desktop \
  --no-write-registry --no-version-check --no-replaceonreboot \
  --only-site --site https://cygwin.mirror.constant.com/ --local-package-dir "$native_cache" \
  --packages mingw64-x86_64-libidn2=2.3.8-2 || die 'Cygwin setup failed'
probe || die 'Cygwin setup left the curl DLL chain incompatible or unreadable; check whether libidn2 2.3.8-2 is available'
