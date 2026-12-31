#!/usr/bin/env bash
# Real tar cache round trips, CA collision and checked-extraction controls.
# Runs on POSIX and native Git Bash; never touches the user's opam root.
# Usage: tools/test-windows-opam-cache.sh [--keep|--list-legs|--only REGEX] [--real SWITCH CYGWIN]
# --real adds a read-only pack of existing roots and a disposable restore;
# requires GNU tar for full archive/content comparison and a mingw OCaml switch.
set -u
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
. "$HERE/../scripts/harness-support.sh"
real_switch= real_cygwin=
fixture_args=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --real)
      [ "$#" -ge 3 ] || { echo '--real needs SWITCH CYGWIN' >&2; exit 2; }
      real_switch=$2 real_cygwin=$3; shift 3 ;;
    *) fixture_args+=("$1"); shift ;;
  esac
done
set -- ${fixture_args[@]+"${fixture_args[@]}"}
harness_args "$@"
harness_require tar perl
harness_scratch test-windows-opam-cache
SRC="$HERE/windows-opam-cache.sh"
# True symbolic-link entries, including unresolved Cygwin absolute and forward
# targets. Construct their headers without ln's MSYS deepcopy behavior.
perl -e '
  for $pair (["./root/bin/a_forward","z_target.exe"], ["./root/etc/a_absolute","/usr/share/cache-fixture-missing"]) {
    $h=pack("a100a8a8a8a12a12a8a1a100a6a2a32a32a8a8a155a12",
      $pair->[0],"0000777","0000000","0000000","00000000000","00000000000",
      "        ","2",$pair->[1],"ustar","00","","","","","","");
    $sum=0; $sum+=$_ for unpack("C*",$h);
    substr($h,148,8)=sprintf("%06o\0 ",$sum); print $h;
  }
  print "\0" x 1024;
' >"$TMP/links.tar"
# The switch's own link, as the hosted runner's compiler install leaves
# bin/flexlink.exe -> flexlink.opt.exe: forward, so its target lands later.
perl -e '
  $h=pack("a100a8a8a8a12a12a8a1a100a6a2a32a32a8a8a155a12",
    "./bin/tool.exe","0000777","0000000","0000000","00000000000","00000000000",
    "        ","2","tool.opt.exe","ustar","00","","","","","","");
  $sum=0; $sum+=$_ for unpack("C*",$h);
  substr($h,148,8)=sprintf("%06o\0 ",$sum); print $h, "\0" x 1024;
' >"$TMP/switch-links.tar"
case "$(uname -s)" in
  # A native program, so the restored link can be run the way dune runs
  # flexlink.exe: by CreateProcess, not through the MSYS runtime.
  MINGW*|MSYS*) msys=1; cp "$(cygpath -S)/hostname.exe" "$TMP/tool.opt.exe" ;;
  *) msys=0; printf 'switch tool\n' >"$TMP/tool.opt.exe" ;;
esac
native_run() { # FILE [ARG...]: run through cmd.exe, which does not follow MSYS link files
  local file=$1; shift
  cmd //c "$(cygpath -w "$(dirname "$file")")\\$(basename "$file")" "$@" 2>&1
}

real_tar=$(command -v tar)
printf 'cache fixture host: %s; %s\n' "$(uname -s)" "$(git --version)"

seed() {
  local base=$1
  mkdir -p "$base/switch/lib" "$base/cygwin/root/usr/x86_64-w64-mingw32/lib" \
    "$base/cygwin/root/etc/pki/ca-trust/extracted/pem/directory-hash" \
    "$base/cygwin/root/etc/setup" "$base/cygwin/root/bin"
  printf 'installed dependency\n' >"$base/switch/lib/dependency"
  printf 'mingw system library\n' >"$base/cygwin/root/usr/x86_64-w64-mingw32/lib/libfixture.a"
  printf 'package metadata\n' >"$base/cygwin/root/etc/setup/installed.db"
  printf 'setup-ocaml fresh CA\n' >"$base/cygwin/root/etc/pki/ca-trust/extracted/pem/directory-hash/ee37c333.0"
}
roundtrip() {
  local subject=$1 name=$2 base="$TMP/$2"
  seed "$base/source"
  MSYS=winsymlinks:sys tar -xf "$TMP/links.tar" -C "$base/source/cygwin" || return 1
  printf 'later symlink target\n' >"$base/source/cygwin/root/bin/z_target.exe"
  MSYS=winsymlinks:sys tar -xf "$TMP/switch-links.tar" -C "$base/source/switch" || return 1
  cp "$TMP/tool.opt.exe" "$base/source/switch/bin/tool.opt.exe"
  bash "$subject" pack "$base/payload" "$base/source/switch" "$base/source/cygwin" >"$base/pack.log" 2>&1 || return 1
  tar -tf "$base/payload/cygwin.tar" >"$base/members"
  if grep -q 'ca-trust/extracted' "$base/members"; then return 1; fi
  # actions/cache archives the payload directory, then restores that directory.
  tar -cf "$base/cache.tar" -C "$base" payload || return 1
  mkdir "$base/download"
  tar -xf "$base/cache.tar" -C "$base/download" || return 1
  seed "$base/fresh"
  rm "$base/fresh/switch/lib/dependency" "$base/fresh/cygwin/root/usr/x86_64-w64-mingw32/lib/libfixture.a" "$base/fresh/cygwin/root/etc/setup/installed.db"
  bash "$subject" restore "$base/download/payload" "$base/fresh/switch" "$base/fresh/cygwin" >"$base/restore.log" 2>&1 || return 1
  [ -L "$base/fresh/cygwin/root/bin/a_forward" ] &&
    [ "$(readlink "$base/fresh/cygwin/root/bin/a_forward")" = z_target.exe ] &&
    [ -L "$base/fresh/cygwin/root/etc/a_absolute" ] &&
    [ "$(readlink "$base/fresh/cygwin/root/etc/a_absolute")" = /usr/share/cache-fixture-missing ] &&
    cmp "$base/source/switch/lib/dependency" "$base/fresh/switch/lib/dependency" &&
    [ ! -L "$base/fresh/switch/bin/tool.exe" ] &&
    cmp "$TMP/tool.opt.exe" "$base/fresh/switch/bin/tool.exe" &&
    { [ "$msys" = 0 ] || native_run "$base/fresh/switch/bin/tool.exe" >"$base/native.log"; } &&
    cmp "$base/source/cygwin/root/usr/x86_64-w64-mingw32/lib/libfixture.a" "$base/fresh/cygwin/root/usr/x86_64-w64-mingw32/lib/libfixture.a" &&
    cmp "$base/source/cygwin/root/etc/setup/installed.db" "$base/fresh/cygwin/root/etc/setup/installed.db" &&
    cmp "$base/source/cygwin/root/etc/pki/ca-trust/extracted/pem/directory-hash/ee37c333.0" "$base/fresh/cygwin/root/etc/pki/ca-trust/extracted/pem/directory-hash/ee37c333.0"
}
# The payload the round trip packs is the restore legs' input: packed by the
# first leg that needs it.
need_payload() {
  [ -s "$TMP/roundtrip/payload/switch.tar" ] || roundtrip "$SRC" roundtrip ||
    { harness_abandon "no payload could be packed: $(cat "$TMP"/roundtrip/*.log 2>&1)"; return 1; }
}
# Roots whose switch lacks its dependency: a restore that went on would put it back.
emptied_roots() { # DIR
  seed "$1"
  rm "$1/switch/lib/dependency"
}
leg_roundtrip() {
  roundtrip "$SRC" roundtrip; report $? 'archive round trip retains dependencies, mingw, symlinks and fresh CA'
  [ "$(tar -tvf "$TMP/roundtrip/payload/switch.tar" | awk '/^l/' | wc -l)" -eq 0 ] &&
    [ -L "$TMP/roundtrip/source/switch/bin/tool.exe" ]
  report $? 'the switch payload stores its linked binary as a file'
}
harness_leg_run 'round trip' leg_roundtrip
# A legacy payload with an actual tar symlink member, independent of Git Bash's
# ln -s copy emulation or the user's Windows symlink privilege.
perl -e '
  $name="./root/etc/pki/ca-trust/extracted/pem/directory-hash/ee37c333.0";
  $h=pack("a100a8a8a8a12a12a8a1a100a6a2a32a32a8a8a155a12",
    $name,"0000777","0000000","0000000","00000000000","00000000000",
    "        ","2","Telekom_Security_TLS_RSA_Root_2023.pem","ustar","00",
    "","","","","","");
  $sum=0; $sum+=$_ for unpack("C*",$h);
  substr($h,148,8)=sprintf("%06o\0 ",$sum);
  print $h, "\0" x 1024;
' >"$TMP/legacy.tar"
ca_collision() {
  local subject=$1 name=$2 base="$TMP/$2" rc=0
  seed "$base"
  mkdir "$base/payload"
  cp "$TMP/roundtrip/payload/switch.tar" "$base/payload/switch.tar"
  cp "$TMP/legacy.tar" "$base/payload/cygwin.tar"
  bash "$subject" restore "$base/payload" "$base/switch" "$base/cygwin" >"$base/restore.log" 2>&1 || rc=$?
  [ "$rc" = 0 ] && [ ! -L "$base/cygwin/root/etc/pki/ca-trust/extracted/pem/directory-hash/ee37c333.0" ] &&
    grep -qx 'setup-ocaml fresh CA' "$base/cygwin/root/etc/pki/ca-trust/extracted/pem/directory-hash/ee37c333.0"
}
leg_collision() {
  need_payload || return
  ca_collision "$SRC" collision; report $? 'cached CA symlink never overlays setup-ocaml regular CA file'
}
harness_leg_run 'CA collision' leg_collision
# A corrupted cache must fail before either root is modified.
leg_corrupt() {
  need_payload || return
  emptied_roots "$TMP/corrupt"
  mkdir "$TMP/corrupt/payload"
  cp "$TMP/roundtrip/payload/switch.tar" "$TMP/corrupt/payload/switch.tar"
  printf 'broken archive' >"$TMP/corrupt/payload/cygwin.tar"
  rc=0
  bash "$SRC" restore "$TMP/corrupt/payload" "$TMP/corrupt/switch" "$TMP/corrupt/cygwin" >"$TMP/corrupt/log" 2>&1 || rc=$?
  [ "$rc" != 0 ] && [ ! -e "$TMP/corrupt/switch/lib/dependency" ]; report $? 'corrupt cache fails before restoring the switch'
}
harness_leg_run 'corrupt cache' leg_corrupt
# Extraction refusal must remain fatal after valid archive listing.
mkdir "$TMP/bin"
cat >"$TMP/bin/tar" <<'SHIM'
#!/usr/bin/env bash
for arg in "$@"; do
  if [ "$arg" = -xf ]; then echo 'fixture extraction refused' >&2; exit 17; fi
done
exec "$CACHE_FIXTURE_TAR" "$@"
SHIM
chmod +x "$TMP/bin/tar"
extraction_refused() {
  local subject=$1 log=$2 base="$2.roots" rc=0
  emptied_roots "$base"
  PATH="$TMP/bin:$PATH" CACHE_FIXTURE_TAR="$real_tar" bash "$subject" restore "$TMP/roundtrip/payload" "$base/switch" "$base/cygwin" >"$log" 2>&1 || rc=$?
  [ "$rc" = 17 ] && grep -q 'fixture extraction refused' "$log" && [ ! -e "$base/switch/lib/dependency" ]
}
leg_refused() {
  need_payload || return
  extraction_refused "$SRC" "$TMP/refusal.log"; report $? 'extraction error stops warm-cache path'
}
harness_leg_run 'extraction refused' leg_refused
# Mutants exercise the same behavioral oracles, with no source-text pass claim.
leg_controls() {
  need_payload || return
  pack_mutant=$(mutant pack-includes-ca '{sub(/tar --exclude="\$ca" -cf/, "tar -cf"); print}')
  if roundtrip "$pack_mutant" mutant-pack; then report 1 'negative control: omitted pack exclusion'; else
    grep -q 'ca-trust/extracted' "$TMP/mutant-pack/members"; report $? 'negative control: omitted pack exclusion'
  fi
  restore_mutant=$(mutant restore-overlays-ca '{sub(/tar --exclude="\$ca" -xf/, "tar -xf"); print}')
  if ca_collision "$restore_mutant" mutant-restore; then report 1 'negative control: omitted restore exclusion'; else
    # The same real symlink archive was listed and restore reached extraction.
    grep -q 'ee37c333.0' "$TMP/mutant-restore/restore.log" || [ -L "$TMP/mutant-restore/cygwin/root/etc/pki/ca-trust/extracted/pem/directory-hash/ee37c333.0" ] ||
      ! grep -qx 'setup-ocaml fresh CA' "$TMP/mutant-restore/cygwin/root/etc/pki/ca-trust/extracted/pem/directory-hash/ee37c333.0"
    report $? 'negative control: omitted restore exclusion'
  fi
  links_mutant=$(mutant pack-keeps-switch-links '{sub(/tar -h -cf/, "tar -cf"); print}')
  if roundtrip "$links_mutant" mutant-links; then report 1 'negative control: switch packed with its symlinks'; else
    grep -q 'switch payload carries a symlink' "$TMP/mutant-links/restore.log"
    report $? 'negative control: switch packed with its symlinks'
  fi
  if [ "$msys" = 1 ]; then
    # Without the refusal too, the link restores as an MSYS system link file,
    # which cmd.exe -- like dune's CreateProcess -- cannot execute.
    unguarded=$(mutant restores-switch-links '{sub(/tar -h -cf/, "tar -cf"); sub(/links=\$\(tar -tvf[^)]*\)/, "links="); print}')
    if roundtrip "$unguarded" mutant-unguarded; then report 1 'negative control: switch restored with system link files'; else
      native_run "$TMP/mutant-unguarded/fresh/switch/bin/tool.exe" | grep -q 'not compatible with the version of Windows'
      report $? 'negative control: switch restored with system link files'
    fi
  else
    skip 'negative control: switch restored with system link files' 'MSYS system link files exist only under Git Bash'
  fi
  error_mutant=$(mutant ignores-extraction-error '{sub(/set -euo pipefail/, "set -uo pipefail"); print}')
  if extraction_refused "$error_mutant" "$TMP/mutant-refusal.log"; then report 1 'negative control: ignored extraction status'; else
    grep -q 'fixture extraction refused' "$TMP/mutant-refusal.log" && grep -q 'restore complete' "$TMP/mutant-refusal.log"
    report $? 'negative control: ignored extraction status'
  fi
  case "$(uname -s)" in
    MINGW*|MSYS*)
      mode_mutant=$(mutant copies-symlinks '{sub(/export MSYS=winsymlinks:sys/, "export MSYS=winsymlinks:deepcopy"); print}')
      if roundtrip "$mode_mutant" mutant-mode; then report 1 'negative control: MSYS deepcopy links'; else
        grep -q 'Cannot create symlink' "$TMP/mutant-mode/restore.log"
        report $? 'negative control: MSYS deepcopy links'
      fi ;;
    *) skip 'negative control: MSYS deepcopy links' 'the symlink-copy mode exists only in MSYS' ;;
  esac
}
harness_leg_run 'controls' leg_controls
leg_real() {
  # Compare every archived member with GNU tar, then execute the restored
  # compiler. Neither pack nor this witness writes to the existing roots.
  case "$(uname -s)" in
    MINGW*|MSYS*) real_switch=$(cygpath -u "$real_switch"); real_cygwin=$(cygpath -u "$real_cygwin") ;;
  esac
  printf 'real switch: %s\nreal Cygwin: %s\n' "$real_switch" "$real_cygwin"
  tar --version
  real_roundtrip() {
    tar --version | grep -q 'GNU tar' || { echo 'real comparison requires GNU tar' >&2; return 1; }
    [ -f "$real_switch/bin/ocamlc.exe" ] && [ -f "$real_cygwin/root/etc/setup/installed.db" ] || {
      echo 'existing mingw switch/Cygwin metadata unavailable' >&2; return 1;
    }
    find "$real_cygwin/root/usr" -path '*mingw*' -name 'lib*.a' -print >"$TMP/real-source-libraries"
    [ -s "$TMP/real-source-libraries" ] || { echo 'no existing Cygwin/mingw system libraries' >&2; return 1; }
    bash "$SRC" pack "$TMP/real-payload" "$real_switch" "$real_cygwin" || return 1
    mkdir "$TMP/real-switch" "$TMP/real-cygwin"
    mkdir -p "$TMP/real-cygwin/root/etc/pki/ca-trust/extracted/pem/directory-hash"
    printf 'setup-ocaml transition CA sentinel\n' >"$TMP/real-cygwin/root/etc/pki/ca-trust/extracted/pem/directory-hash/ee37c333.0"
    bash "$SRC" restore "$TMP/real-payload" "$TMP/real-switch" "$TMP/real-cygwin" || return 1
    tar -df "$TMP/real-payload/switch.tar" -C "$TMP/real-switch" || return 1
    tar -df "$TMP/real-payload/cygwin.tar" -C "$TMP/real-cygwin" || return 1
    cmp "$real_cygwin/root/etc/setup/installed.db" "$TMP/real-cygwin/root/etc/setup/installed.db" || return 1
    grep -qx 'setup-ocaml transition CA sentinel' "$TMP/real-cygwin/root/etc/pki/ca-trust/extracted/pem/directory-hash/ee37c333.0" || return 1
    printf 'restored compiler: '
    if [ "$msys" = 1 ]; then native_run "$TMP/real-switch/bin/ocamlc.exe" -version || return 1
    else "$TMP/real-switch/bin/ocamlc.exe" -version || return 1; fi
    printf 'retained system libraries: %s\n' "$(wc -l <"$TMP/real-source-libraries")"
  }
  real_roundtrip; report $? 'existing switch/Cygwin archive contents, metadata, compiler and fresh CA'
}
[ -z "$real_switch" ] || harness_leg_run 'existing roots' leg_real
finish
