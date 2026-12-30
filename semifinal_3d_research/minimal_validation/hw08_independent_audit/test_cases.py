from playwright.sync_api import sync_playwright
from pathlib import Path
import json
a=Path(__file__).resolve().parent
with sync_playwright() as pw:
 browser=pw.chromium.launch(channel='chrome',headless=True,args=['--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'])
 page=browser.new_page(offline=True,viewport={'width':1366,'height':768})
 errors=[]
 page.on('pageerror',lambda e:errors.append(str(e)))
 page.on('request',lambda req:errors.append('external') if req.url.startswith('http') else None)
 page.goto((a/'三维复核对照.html').as_uri())
 for num,match in [(809,'会失去命中'),(830,'可以挽回命中'),(775,'均暂停')]:
  page.locator('[data-id="E10811-%d"]'%num).click(timeout=3800)
  page.evaluate("()=>{for(let i=0;i<9;i++){window.__hw08.finishAnim();window.__hw08.next()}window.__hw08.finishAnim()}")
  panel=page.locator('#rightBody')
  page.screenshot(path=str(a/('sample%d.png'%num)))
  print(num,panel.inner_text()[:95],errors)
  assert match in panel.inner_text()
  page.locator('[data-branch="3"]').click(timeout=4000)
  page.evaluate("()=>window.__hw08.finishAnim()")
  assert page.locator('#btnCfExit').count()==1
  page.locator('#btnCfExit').click(timeout=4000)
  assert not errors
 browser.close()
 print('ok')
