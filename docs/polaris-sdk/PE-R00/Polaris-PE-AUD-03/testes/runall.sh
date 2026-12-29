#!/bin/bash
# $1=binário $2=saída ; cada teste em processo próprio
: > $2
for t in $($1 --list 2>/dev/null | grep ': test' | sed 's/: test//'); do
  grep -qx "$t" /home/claude/w/done_$(basename $2) 2>/dev/null && continue
  r=$(timeout 60 $1 --exact "$t" --test-threads=1 2>&1); rc=$?
  s=ok; [ $rc != 0 ] && s="FAIL($rc)"; echo "$r" | grep -q '1 ignored' && s=ignored
  echo "$t $s $(echo "$r" | grep -A1 'panicked at' | tail -1 | cut -c1-160)" >> $2
done
