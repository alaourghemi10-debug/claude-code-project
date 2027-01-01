#!/usr/bin/env bash
# Installs the channel's skills into ~/.claude/skills without overwriting existing ones.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); dest="${SKILLS_DIR:-$HOME/.claude/skills}"; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
mkdir -p "$dest"
put(){ [ -e "$dest/$2" ] || cp -R "$1" "$dest/$2"; }
get(){ git clone -q --depth 1 --filter=blob:none --sparse "https://github.com/$1" "$tmp/$2"; git -C "$tmp/$2" sparse-checkout set "${@:3}"; }
get remotion-dev/skills rem skills & a=$!; get maverickmaltin/claude-animate-skills ani skills & b=$!
get Jakeschincariol/youtube-agent-skill yt skills & c=$!; get lemomo-ai/lemo-opuscar lemo plugin & d=$!
get DietrichGebert/ponytail pony skills & e=$!; get vercel-labs/agent-skills ver skills & f=$!
get elevenlabs/skills el text-to-speech music sound-effects setup-api-key & g=$!
for p in $a $b $c $d $e $f $g; do wait "$p"; done
for s in "$tmp"/rem/skills/*/ "$tmp"/ani/skills/*/ "$tmp"/yt/skills/yt-*/ "$tmp"/lemo/plugin/skills/lemo-opuscar/ "$tmp"/pony/skills/ponytail/ "$tmp"/ver/skills/deploy-to-vercel/; do put "${s%/}" "$(basename "$s")"; done
for s in text-to-speech music sound-effects setup-api-key; do put "$tmp/el/$s" "elevenlabs-$s"; done
put "$here/qanat-alanbiya" qanat-alanbiya
echo "OK: $(ls -d "$dest"/*/SKILL.md | wc -l) skills in $dest"
