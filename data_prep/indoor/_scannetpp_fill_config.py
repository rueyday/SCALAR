#!/usr/bin/env python3
"""Fill token + data_root into download_scannetpp.yml, then VERIFY.

The placeholders carry angle brackets (`<YOUR_TOKEN_HERE>`); substituting the
bare word would leave `<token>` behind and every request would 401.  Both forms
are handled and the result is checked before anything is written.
"""
import re
import sys

path, token, dest = sys.argv[1:4]
s = open(path).read()
s = re.sub(r'<?YOUR_TOKEN_HERE>?', token, s)
s = re.sub(r'<?DOWNLOAD_LOCATION_HERE>?', dest, s)
left = [w for w in ('YOUR_TOKEN_HERE', 'DOWNLOAD_LOCATION_HERE') if w in s]
if left:
    sys.exit(f'placeholder(s) still present after substitution: {left}')
if f'token: {token}' not in s or f'data_root: {dest}' not in s:
    sys.exit('token/data_root lines did not take the expected form')
open(path, 'w').write(s)
red = re.sub(re.escape(token), '<TOKEN>', s)
print('--- config (token redacted) ---')
for ln in red.splitlines():
    if ln.startswith(('token:', 'data_root:', 'metadata_only:', 'dry_run:',
                      'download_splits:')):
        print('   ' + ln)
