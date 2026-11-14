"""Render the standalone report and verify it in Chromium, entirely on Modal."""
from pathlib import Path
import modal
app=modal.App('ripple-mojo-infographic')
volume=modal.Volume.from_name('ripple-max-workspace',create_if_missing=True,version=2)
image=(modal.Image.from_registry('ubuntu:24.04',add_python='3.12')
       .pip_install('playwright==1.56.0')
       .run_commands('python -m playwright install --with-deps chromium')
       .add_local_file(Path(__file__).resolve().parent/'mojo_tools/infographic.html','/opt/infographic.html'))
@app.function(image=image,cpu=2,memory=4096,timeout=1800,volumes={'/workspace':volume})
def render():
    import json,statistics,html
    from playwright.sync_api import sync_playwright
    root=Path('/workspace')
    reports={n:json.loads((root/f'benchmark-{n}.json').read_text()) for n in ('max','vllm')}
    data=[]
    for length,c in [(128,1),(512,1),(1152,1),(512,8)]:
        row={'key':f'{length},{c}','label':f'{length:,} input tokens / 128 output tokens / concurrency {c}'}
        for engine,report in reports.items():
            rs=[r for r in report['rows'] if r['input_tokens']==length and r['concurrency']==c]
            row[engine]={'throughput':statistics.median(r['aggregate_output_tokens_per_second'] for r in rs),
                         'ttft':statistics.median(r['median_ttft_ms'] for r in rs)}
        data.append(row)
    table='<table><thead><tr><th>Input / concurrency</th><th>MAX tok/s</th><th>vLLM tok/s</th><th>Measured lead</th></tr></thead><tbody>'
    for r in data:
        m,v=r['max']['throughput'],r['vllm']['throughput']
        table+=f'<tr><td>{r["key"].replace(","," / ")}</td><td>{m:.2f}</td><td>{v:.2f}</td><td>{"MAX" if m>v else "vLLM"} {max(m,v)/min(m,v):.2f}×</td></tr>'
    table+='</tbody></table>'
    text=Path('/opt/infographic.html').read_text().replace('__DATA__',json.dumps(data)).replace('__TABLE__',table)
    text=text.replace('__GPU__',html.escape(reports['max']['gpu']))
    text=text.replace('__VERSIONS__',html.escape('vLLM '+reports['vllm']['versions']['vllm']+' · '+json.dumps(reports['max']['versions'])))
    path=root/'ripple-mojo-infographic.html';path.write_text(text)
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
        page=browser.new_page(viewport={'width':1440,'height':1100},device_scale_factor=1)
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(path.as_uri());page.screenshot(path=str(root/'infographic-desktop.png'),full_page=True)
        assert not errors,errors
        assert page.locator('#max-value').inner_text()!=''
        page.locator('[data-shape="512,8"]').click()
        assert 'concurrency 8' in page.locator('#units').inner_text()
        page.locator('[data-metric="ttft"]').click()
        assert 'Milliseconds' in page.locator('#units').inner_text()
        for width in [320,390,768,1440]:
            page.set_viewport_size({'width':width,'height':950})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),f'Overflow at {width}'
        page.set_viewport_size({'width':390,'height':950})
        page.screenshot(path=str(root/'infographic-mobile.png'),full_page=True)
        page.locator('[data-metric="throughput"]').click()
        page.locator('[data-shape="512,1"]').click()
        page.pdf(path=str(root/'ripple-mojo-infographic.pdf'),format='A4',print_background=True,margin={'top':'12mm','bottom':'12mm','left':'10mm','right':'10mm'})
        browser.close()
    report={'status':'passed','browser_errors':errors,'checked_widths':[320,390,768,1440],
            'checks':['workload switch','metric switch','responsive overflow','desktop screenshot','mobile screenshot','print export']}
    (root/'infographic-qa.json').write_text(json.dumps(report,indent=2));volume.commit();print(report)
@app.local_entrypoint()
def main():
    render.remote()
