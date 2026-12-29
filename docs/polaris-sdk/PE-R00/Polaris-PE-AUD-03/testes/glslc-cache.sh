#!/bin/bash
# cache transparente do glslc real (só guarda compilações com sucesso)
R=/home/claude/w/tc/bin/glslc
[ "$1" = "--version" ] && exec $R --version
args=(); out=""; prev=""
for a in "$@"; do if [ "$prev" = "-o" ]; then out="$a"; args+=("OUT"); else args+=("$a"); fi; prev="$a"; done
k=$( (echo "${args[@]}"; cat *.comp *.glsl shaders/*.glsl shaders/*.comp 2>/dev/null) | sha256sum | cut -c1-40)
C=/home/claude/w/scache/$k
[ -f $C ] && exec cp $C "$out"
$R "$@" || exit $?
cp "$out" $C.tmp && mv $C.tmp $C
