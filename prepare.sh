set -eu
ref=caaf519ff0c8c872a6d7c02d73b5509b14276651
if [ ! -d upstream ]; then
 git init -q upstream
 git -C upstream remote add origin https://github.com/bhouston/three-dlss-nr.git
 git -C upstream fetch --depth 1 origin "$ref"
 git -C upstream checkout -q --detach FETCH_HEAD
fi
test "$(git -C upstream rev-parse HEAD)" = "$ref"
git -C upstream submodule update --init --depth 1
node upstream/packages/three-dlss-nr/scripts/bundle-reference.mjs
