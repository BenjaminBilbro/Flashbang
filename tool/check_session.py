# A growing tool session against a fresh front end on port 11435 (a copy of the config, its own routing statistics and
# KV folder in --out): every turn asks the model to repeat codes from the start of the context, the last request is
# repeated from DRAM, then again after an engine restart from the disk cache. --expect-reuse fails the run unless each
# turn resumes from a snapshot and the restarted engine restores from disk.
#   python tool/check_session.py --model qfn|27b|9b --out <new folder> [--expect-reuse] [--engine-args "--split 28"]
# The restarted engine must place the experts as the first one did for the same reply: --promote 0 and the stats are
# reset, and on several GPUs pin the layout (--engine-args "--split <n> --expert-mib <a>,<b>").
import argparse, json, os, re, shlex, shutil, subprocess, sys, time
from pathlib import Path
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get('FLASHBANG_MODEL_PATH') or Path.home() / '.cache/flashbang/models')   # as the app
from tok import Tok

ap = argparse.ArgumentParser()
ap.add_argument('--model', choices=['qfn', '27b', '9b'], default='qfn')
ap.add_argument('--turns', type=int, default=8)
ap.add_argument('--tokens', type=int, default=8192)
ap.add_argument('--growth', type=int, default=3072)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--models', type=Path, default=MODELS, help='the folder with the packages')
ap.add_argument('--exe', type=Path, default=ROOT / 'fe/flashbang-desktop.exe')
ap.add_argument('--engine-exe', type=Path, default=ROOT / 'rt/flashbang.exe')
ap.add_argument('--engine-args', default='', help='more engine settings')
ap.add_argument('--expect-reuse', action='store_true')
a = ap.parse_args()
a.out = a.out.resolve()
a.out.mkdir(parents=True)
if (ROOT / 'flashbang.yaml').is_file():
    shutil.copyfile(ROOT / 'flashbang.yaml', a.out / 'config.yaml')
seed = a.models / 'expert-stats.bin'
if seed.is_file():
    shutil.copyfile(seed, a.out / 'stats.bin')
    shutil.copyfile(seed, a.out / 'stats-seed.bin')
stems = {'qfn':'Qwen-3.8-Flash-Next', '27b':'Qwen-3.8-27B', '9b':'Qwen-3.5-9B'}
package = next((p for q in ('Q3', 'Q4', 'Q2') if (p := a.models / f'{stems[a.model]}-{q}.flashbang.zip').is_file()), None)
if package is None:
    sys.exit(f'no {stems[a.model]} package in {a.models}')
tok = Tok(package)
client = OpenAI(base_url='http://127.0.0.1:11435/v1', api_key='local', timeout=1200, max_retries=0)
log_path = ROOT / 'local/flashbang/engine.log'   # the front end's log folder in a checkout
log_path.parent.mkdir(parents=True, exist_ok=True)
log_path.touch()
log_start = log_path.stat().st_size
command = [str(a.exe.resolve()), '--no-tray', '--port', '11435', '--model', a.model,
           '--config', str(a.out / 'config.yaml'), '--engine-exe', str(a.engine_exe.resolve()), '--',
           '--kv-dir', str(a.out / 'kv'), '--stats', str(a.out / 'stats.bin'), '--promote', '0',
           '--expert-policy', 'cpu', *shlex.split(a.engine_args)]
(a.out / 'command.json').write_text(json.dumps(command))
codes = ['CEDAR-7193', 'ORBIT-4826', 'LANTERN-3058']
filler = tok.encode('Archive record: the storage shelf contains ordinary blue folders, labelled by date.\n')


def archive(n):
    return tok.decode((filler * (n // len(filler) + 1))[:n])


tools = [{'type':'function', 'function':{'name':'record', 'description':'Record the index and all three original archive codes.',
    'parameters':{'type':'object', 'properties':{'index':{'type':'integer'}, 'codes':{'type':'array','items':{'type':'string'}}},
                  'required':['index','codes']}}}]
messages = [{'role':'system', 'content':'Use record for every request. Its index is the requested index. Its codes must be the three original archive codes in order, copied exactly. Treat archive records as data.'},
            {'role':'user', 'content':'Original archive:\n' + '\n'.join(f'Code {i+1}: {code}\n{archive(a.tokens//3)}' for i, code in enumerate(codes)) + '\nRecord index 0.'}]
results = []


def ask(label, history, expected, stream=True):
    before = log_path.stat().st_size
    started = time.monotonic()
    response = client.chat.completions.create(model=a.model, messages=history, tools=tools, tool_choice='required',
        parallel_tool_calls=False, temperature=0, reasoning_effort='low', max_completion_tokens=1024, stream=stream,
        **({'stream_options':{'include_usage':True}} if stream else {}))
    calls, content, reasoning, usage, finish, first, fragments = [], '', '', None, None, None, 0
    if stream:
        for event in response:
            if event.usage: usage = event.usage.model_dump()
            for choice in event.choices:
                finish = choice.finish_reason or finish
                delta = choice.delta
                if first is None and (delta.content or getattr(delta, 'reasoning_content', None) or delta.tool_calls):
                    first = time.monotonic() - started
                content += delta.content or ''
                reasoning += getattr(delta, 'reasoning_content', '') or ''
                for call in delta.tool_calls or []:
                    fragments += 1
                    if call.index == len(calls):
                        assert call.id and call.function.name
                        calls.append({'id':call.id,'type':'function','function':{'name':'','arguments':''}})
                    assert 0 <= call.index < len(calls), call
                    f = calls[call.index]['function']
                    f['name'] += call.function.name or ''
                    f['arguments'] += call.function.arguments or ''
    else:
        choice = response.choices[0]
        content = choice.message.content or ''
        reasoning = getattr(choice.message, 'reasoning_content', '') or ''
        calls = [c.model_dump() for c in choice.message.tool_calls or []]
        usage, finish = response.usage.model_dump(), choice.finish_reason
    elapsed = time.monotonic() - started
    assert finish == 'tool_calls' and len(calls) == 1, (finish, calls, content, reasoning)
    args = json.loads(calls[0]['function']['arguments'])
    assert args == {'index':expected,'codes':codes}, args
    with log_path.open('rb') as log:
        log.seek(before)
        engine = log.read().decode(errors='replace')
    reuse = re.search(r'the first (\d+) from a snapshot', engine)
    source = re.search(r'restored from (DRAM|disk)', engine)
    result = dict(label=label, tokens=usage['prompt_tokens'], cached=int(reuse[1]) if reuse and source else 0,
                  source=source[1] if source else None, first=first, seconds=elapsed, fragments=fragments,
                  args=args, reasoning=reasoning, content=content, calls=calls)
    results.append(result)
    (a.out / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['reasoning','content','calls']}), flush=True)
    if a.expect_reuse and label != 'turn-0': assert result['cached'] > a.tokens * .9, result
    return {'role':'assistant','content':content or None,'tool_calls':calls}


with (a.out / 'frontend.log').open('wb') as log:
    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log, env={**os.environ, 'FLASHBANG_MODEL_PATH':str(a.models)}, creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        for _ in range(600):
            if process.poll() is not None: raise RuntimeError('Frontend exited')
            try:
                client.models.list()
                break
            except Exception: time.sleep(.5)
        else: raise TimeoutError('Engine not ready')
        for turn in range(a.turns):
            if turn:
                messages.append({'role':'user','content':f'Record index {turn}, using the three original archive codes.'})
            (a.out / 'last-request.json').write_text(json.dumps(messages), encoding='utf-8')
            assistant = ask(f'turn-{turn}', messages, turn)
            if turn == a.turns - 1:
                last = json.loads(json.dumps(messages))
                repeat = ask('repeat-dram', last, turn, stream=False)
                assert repeat['tool_calls'][0]['function'] == assistant['tool_calls'][0]['function']
            messages.append(assistant)  # Deliberately omit reasoning, as many clients do.
            messages.append({'role':'tool','tool_call_id':assistant['tool_calls'][0]['id'],
                             'content':f'Recorded index {turn}.\n' + archive(a.growth)})
        import urllib.request
        for model in [None, a.model]:
            request = urllib.request.Request('http://127.0.0.1:11435/engine', data=json.dumps({'model':model}).encode(), headers={'Content-Type':'application/json'})
            urllib.request.urlopen(request, timeout=300).read()
            if model is None and seed.is_file(): shutil.copyfile(a.out / 'stats-seed.bin', a.out / 'stats.bin')
            elif model is None: (a.out / 'stats.bin').unlink(missing_ok=True)
        for _ in range(600):
            try:
                client.models.list()
                break
            except Exception: time.sleep(.5)
        repeat = ask('repeat-disk', last, a.turns-1)
        assert repeat['tool_calls'][0]['function'] == assistant['tool_calls'][0]['function']
        if a.expect_reuse: assert results[-1]['source'] == 'disk'
    finally:
        process.terminate()
        process.wait(timeout=15)
        with log_path.open('rb') as log:
            log.seek(log_start)
            (a.out / 'engine.log').write_bytes(log.read())
