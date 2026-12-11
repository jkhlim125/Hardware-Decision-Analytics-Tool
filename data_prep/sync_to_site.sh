#!/bin/sh
# Copy the dashboard (canonical copy in docs/) into the portfolio site repository.
# Usage: data_prep/sync_to_site.sh <site repo dir>
set -eu
SITE="$1"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
REV="$(git -C "$HERE" rev-parse --short HEAD)"
mkdir -p "$SITE/data"
cp "$HERE/docs/dashboard.js" "$HERE/docs/dashboard.css" "$SITE/"
cp "$HERE/docs/data/hwnas-cifar10.js" "$HERE/docs/data/urop-cifar10.js" "$SITE/data/"
echo "copied dashboard from Hardware-Decision-Analytics-Tool@$REV into $SITE"
