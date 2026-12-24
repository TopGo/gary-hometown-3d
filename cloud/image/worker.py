"""启动器：从存储桶拉最新的 agent.py 再跑，改逻辑不用重建镜像。"""
import os, sys, json, urllib.request, subprocess
B = os.environ['BUCKET']; A = os.environ.get('AGENT', 'code/agent.py')
def tok():
    r = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token', headers={'Metadata-Flavor': 'Google'})
    return json.load(urllib.request.urlopen(r, timeout=20))['access_token']
u = f'https://storage.googleapis.com/storage/v1/b/{B}/o/{urllib.request.quote(A, safe="")}?alt=media'
src = urllib.request.urlopen(urllib.request.Request(u, headers={'Authorization': 'Bearer ' + tok()}), timeout=60).read()
open('/tmp/agent.py', 'wb').write(src)
sys.exit(subprocess.call(['python3', '-u', '/tmp/agent.py'] + sys.argv[1:]))
