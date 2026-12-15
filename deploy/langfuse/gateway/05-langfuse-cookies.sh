#!/bin/sh
set -eu
# Load the njs module shipped with this nginx image, including for nginx -t
# and subsequent reloads. The entrypoint runs again on container restart.
directive='load_module modules/ngx_http_js_module.so;'
if ! grep -Fxq "$directive" /etc/nginx/nginx.conf; then
    sed -i "1i $directive" /etc/nginx/nginx.conf
fi
