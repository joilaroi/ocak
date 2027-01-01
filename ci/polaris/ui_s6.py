#!/usr/bin/env python3
"""Browser checks of ui.html against a simulated server (no model, no GPU). Not part of check.py: needs Playwright with
Chromium. `UI=path` tests another copy of the page; arguments select tests by substring."""
import copy, json, os, pathlib, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from playwright.sync_api import sync_playwright

UI = pathlib.Path(os.environ.get('UI') or pathlib.Path(__file__).resolve().parents[2] / 'crates/ocak-server/src/ui.html')
XSS = '<img src=x onerror="window.pwned=1">'
GIB = 1 << 30


def model(mid, residency='cold_catalog', size=2 * GIB, sha='a' * 64):
    return {'id': mid, 'aliases': [], 'arch': 'qwen3', 'quant': 'Q4', 'size_bytes': size, 'sha256': sha, 'engine': 'native-vulkan',
            'residency': residency, 'is_mmproj': False, 'modalities': ['text']}


class World:
    def reset(self):
        self.lock = threading.RLock()
        self.models = [model('alpha', 'active_gpu'), model('beta')]
        self.gpu = {'vram_total_bytes': 8 * GIB, 'vram_used_bytes': 0, 'gtt_total_bytes': 8 * GIB, 'gtt_used_bytes': 0,
                    'power_watts': 0.0, 'temp_celsius': 40.0, 'gpu_busy_percent': 0}
        self.active = None
        self.mode = {}          # endpoint name -> behaviour
        self.log = []           # (method, path, body)
        self.release = threading.Event()
        self.chats = {}
        self.sse = True

    def snapshot(self):
        with self.lock:
            return {'gpu': copy.deepcopy(self.gpu), 'gpu_devices': [], 'selected_gpu': None, 'host_memory': {}, 'cpu': {}, 'hip': {'detail': ''},
                    'tokens_generated_total': 0, 'kv_radix_hits_total': 0, 'prompt_tokens_total': 0, 'requests_total': 0,
                    'sleep_idle_seconds': 0, 'models': copy.deepcopy(self.models), 'active': copy.deepcopy(self.active)}

    def set(self, mid, **kw):
        with self.lock:
            next(m for m in self.models if m['id'] == mid).update(kw)

    def count(self, method, part):
        return sum(1 for m, p, _ in self.log if m == method and part in p)


W = World()
W.reset()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, kind='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        return self.rfile.read(int(self.headers.get('Content-Length') or 0))

    def do_GET(self):
        w, p = W, self.path
        w.log.append(('GET', p, b''))
        try:
            if p in ('/', '/ui'):
                return self.send(200, UI.read_bytes(), 'text/html; charset=utf-8')
            if p == '/v1/ocak/events':
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                release = w.release
                while w is W and release is W.release:
                    if w.sse:
                        self.wfile.write(('data: ' + json.dumps(w.snapshot()) + '\n\n').encode())
                        self.wfile.flush()
                    time.sleep(0.1)
                return
            if p == '/v1/ocak/status':
                if w.mode.get('status') == 'stale-once':
                    w.mode.pop('status')
                    old = w.mode.pop('stale_snapshot')
                    time.sleep(0.6)
                    return self.send(200, old)
                return self.send(200, w.snapshot())
            if p == '/v1/ocak/chats':
                mode = w.mode.get('list')
                if mode == 'fail':
                    return self.send(500, {'error': {'message': 'disk gone'}})
                if mode == 'hold':
                    snapshot = list(w.chats.values())
                    w.release.wait(10)
                    return self.send(200, snapshot)
                return self.send(200, list(w.chats.values()))
            if p == '/v1/ocak/hf/downloads':
                return self.send(200, {'downloads': w.mode.get('jobs', []), 'models_dir': '/m'})
            if p == '/v1/ocak/starter':
                return self.send(200, {'picks': []})
            return self.send(404, {})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_PUT(self):
        b = self.body()
        W.log.append(('PUT', self.path, b))
        if '/chats/' in self.path:
            mode = W.mode.get('put')
            if mode == 'fail':
                return self.send(500, {'error': {'message': 'disk full'}})
            if mode == 'slow-first' and W.count('PUT', '/chats/') == 1:
                time.sleep(0.6)
            chat = json.loads(b)
            W.chats[chat['id']] = chat
            return self.send(200, {'id': chat['id']})
        return self.send(404, {})

    def do_DELETE(self):
        W.log.append(('DELETE', self.path, b''))
        if W.mode.get('delete') == 'fail':
            return self.send(500, {'error': {'message': 'locked'}})
        W.chats.pop(self.path.rsplit('/', 1)[-1], None)
        return self.send(204, b'')

    def do_POST(self):
        b = self.body()
        w, p = W, self.path
        w.log.append(('POST', p, b))
        try:
            if p.startswith('/v1/ocak/models/'):
                mid, op = p.split('/')[-2:]
                mode = w.mode.get(op, 'ok')
                target = 'active_gpu' if op == 'load' else 'warm_sleep'
                if mode == 'fail':
                    return self.send(500, {'error': 'projector does not fit'})
                if mode == 'nochange':
                    return self.send(200, {'status': target, 'model': mid})
                if mode == 'drop':
                    w.set(mid, residency=target)
                    self.close_connection = True
                    return
                if mode == 'hold':
                    if op == 'load':
                        w.set(mid, residency='loading')
                    w.release.wait(10)
                w.set(mid, residency=target)
                return self.send(200, {'status': target, 'model': mid})
            if p == '/v1/chat/completions':
                mode = w.mode.get('chat', 'ok')
                if mode == 'fail':
                    return self.send(500, {'error': {'message': 'out of device memory'}})
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()

                def chunk(o):
                    self.wfile.write(('data: ' + json.dumps(o) + '\n\n').encode())
                    self.wfile.flush()
                text = w.mode.get('text', 'hello')
                chunk({'choices': [{'delta': {'content': text}}]})
                if mode == 'hold':
                    w.release.wait(10)
                if mode == 'truncate':
                    return
                chunk({'choices': [{'delta': {}, 'finish_reason': 'stop'}], 'timings': w.mode.get('timings', {'prompt_n': 0, 'predicted_n': 0})})
                self.wfile.write(b'data: [DONE]\n\n')
                return
            if '/hf/downloads/' in p and w.mode.get('job') == 'fail':
                return self.send(500, {'error': {'message': 'no such job'}})
            return self.send(200, {})
        except (BrokenPipeError, ConnectionResetError):
            pass


TESTS = []


def test(f):
    TESTS.append(f)
    return f


def text_of(page, selector):
    return page.eval_on_selector_all(selector, 'e => e.map(x => x.textContent).join(" ")')


def wait_text(page, selector, needle, timeout=3000):
    page.wait_for_function('([s, n]) => [...document.querySelectorAll(s)].some(e => e.textContent.includes(n))', arg=[selector, needle], timeout=timeout)


def wait_until(cond, timeout=3):
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, 'condition not reached'
        time.sleep(0.02)


def dash(page):
    page.click('#tabDash')
    page.wait_for_selector('#models tr')


def row(page, mid):
    return page.locator('#models tr').filter(has=page.locator('td.name', has_text=mid))


def btn(page, mid, name):
    return row(page, mid).get_by_role('button', name=name, exact=True)


def send(page, text='hi'):
    page.fill('#input', text)
    page.press('#input', 'Enter')


ANY = '#toast, #models, #notice'


# ---------------- model operations ----------------
@test
def unload_is_reported_only_when_status_confirms(page):
    dash(page)
    btn(page, 'alpha', 'Unload').click()
    wait_text(page, '#toast', 'alpha unloaded')
    assert W.count('POST', '/alpha/sleep') == 1


@test
def http_200_without_change_is_not_success(page):
    W.mode['sleep'] = 'nochange'
    dash(page)
    btn(page, 'alpha', 'Unload').click()
    wait_text(page, ANY, 'not confirmed', 8000)
    assert 'alpha unloaded' not in text_of(page, '#toast')
    assert W.count('POST', '/alpha/sleep') == 1


@test
def load_failure_shows_the_reason_and_retries_only_on_request(page):
    W.mode['load'] = 'fail'
    dash(page)
    btn(page, 'beta', 'Load').click()
    wait_text(page, ANY, 'projector does not fit')
    page.wait_for_timeout(600)
    assert W.count('POST', '/beta/load') == 1
    W.mode['load'] = 'ok'
    btn(page, 'beta', 'Retry').click()
    wait_text(page, '#toast', 'beta loaded')
    assert W.count('POST', '/beta/load') == 2


@test
def pending_load_stays_blocked_across_table_rebuilds_and_keeps_focus(page):
    W.mode['load'] = 'hold'
    dash(page)
    btn(page, 'beta', 'Load').focus()
    page.keyboard.press('Enter')
    wait_text(page, '#models', 'Loading')
    page.wait_for_timeout(500)   # the status now says `loading`: the table has been rebuilt
    button = row(page, 'beta').locator('button', has_text='Load').first
    button.click(force=True)
    button.click(force=True)
    page.wait_for_timeout(300)
    assert W.count('POST', '/beta/load') == 1
    assert page.evaluate('document.activeElement.textContent').startswith('Loading'), 'focus lost'
    W.release.set()
    wait_text(page, '#toast', 'beta loaded')


@test
def retry_is_refused_when_the_model_file_changed(page):
    W.mode['load'] = 'fail'
    dash(page)
    btn(page, 'beta', 'Load').click()
    wait_text(page, ANY, 'projector does not fit')
    W.sse = False
    W.set('beta', size_bytes=3 * GIB, sha256='b' * 64)
    page.wait_for_timeout(200)
    btn(page, 'beta', 'Retry').click()   # the page has not seen the change yet: it must ask the server first
    wait_text(page, ANY, 'changed')
    assert W.count('POST', '/beta/load') == 1


@test
def reload_seen_while_unloading_discards_the_old_answer(page):
    W.mode['sleep'] = 'hold'
    dash(page)
    btn(page, 'alpha', 'Unload').click()
    wait_until(lambda: W.count('POST', '/alpha/sleep') == 1)
    W.set('alpha', residency='loading')
    page.wait_for_timeout(400)
    W.set('alpha', residency='active_gpu')
    page.wait_for_timeout(400)
    W.mode['sleep'] = 'nochange'
    held, W.release = W.release, threading.Event()
    W.mode['sleep'] = 'ok'
    W.sse = False   # the late answer must not be read as news about the reloaded model
    held.set()
    wait_text(page, ANY, 'reloaded')
    assert 'alpha unloaded' not in text_of(page, '#toast')


@test
def late_status_answer_does_not_overwrite_a_newer_event(page):
    W.mode['sleep'] = 'hold'
    dash(page)
    btn(page, 'alpha', 'Unload').click()
    wait_until(lambda: W.count('POST', '/alpha/sleep') == 1)
    W.mode['stale_snapshot'] = W.snapshot()   # alpha still loaded
    W.mode['status'] = 'stale-once'
    W.release.set()
    wait_text(page, '#toast', 'alpha unloaded', 8000)
    W.sse = False
    page.wait_for_timeout(1000)
    assert 'Loaded' not in row(page, 'alpha').locator('.pill').text_content()


@test
def lost_answer_is_resolved_from_status(page):
    W.mode['load'] = 'drop'
    dash(page)
    btn(page, 'beta', 'Load').click()
    wait_text(page, '#toast', 'beta loaded', 8000)
    assert W.count('POST', '/beta/load') == 1


@test
def co_resident_counts_as_loaded(page):
    W.set('beta', residency='co_resident')
    dash(page)
    btn(page, 'beta', 'Unload').wait_for()
    assert btn(page, 'beta', 'Unload').is_enabled()
    assert btn(page, 'beta', 'Delete').is_disabled()
    assert 'co_resident' not in text_of(page, '#models')


@test
def menu_unload_shows_pending_and_does_not_switch_selection(page):
    W.mode['sleep'] = 'hold'
    page.click('#modelBtn')
    page.click('#modelMenu .mf button:has-text("Unload")')
    wait_text(page, '#modelMenu', 'Unloading')
    page.locator('#modelMenu .mi', has_text='beta').click()
    W.release.set()
    wait_text(page, '#toast', 'alpha unloaded')
    assert page.text_content('#modelName') == 'beta'


@test
def download_cancel_failure_is_shown(page):
    W.mode['jobs'] = [{'id': 'j1', 'state': 'running', 'done': 1, 'total': 2, 'speed': 0, 'repo': 'r', 'files': [{'name': 'f', 'model': 'f'}]}]
    W.mode['job'] = 'fail'
    page.click('#tabDl')
    page.click('#dlJobs button:has-text("Cancel")')
    wait_text(page, '#dlJobs', 'no such job')


@test
def a_slow_load_says_so_without_cancelling_or_repeating(page):
    # Test only: the page's 20 s reminder fires after 0.2 s.
    page.add_init_script('(() => { const t = window.setTimeout; window.setTimeout = (f, ms, ...a) => t(f, ms === 20000 ? 200 : ms, ...a); })()')
    page.reload()
    W.mode['load'] = 'hold'
    dash(page)
    btn(page, 'beta', 'Load').click()
    wait_text(page, '#toast', 'Still waiting')
    assert W.count('POST', '/beta/load') == 1
    W.release.set()
    wait_text(page, '#toast', 'beta loaded')


@test
def the_next_message_uses_the_newly_picked_model(page):
    page.click('#modelBtn')
    page.locator('#modelMenu .mi', has_text='beta').click()
    send(page)
    wait_text(page, '#thread', 'hello')
    body = next(b for m, p, b in W.log if m == 'POST' and 'completions' in p)
    assert json.loads(body)['model'] == 'beta'


@test
def the_hidden_sidebar_of_a_narrow_screen_is_out_of_reach(page):
    page.set_viewport_size({'width': 390, 'height': 800})
    page.wait_for_timeout(400)
    reach = '(() => { const b = document.getElementById("newChatBtn"); b.focus(); return document.activeElement === b })()'
    assert page.evaluate(reach) is False
    page.click('#menuBtn')
    page.wait_for_timeout(400)
    assert page.evaluate(reach) is True


# ---------------- generation ----------------
@test
def stop_marks_the_reply_and_announces_it(page):
    W.mode['chat'] = 'hold'
    send(page)
    wait_text(page, '#thread', 'hello')
    page.click('#sendBtn')
    wait_text(page, '#thread', 'stopped')
    wait_text(page, '#announce', 'stopped')


@test
def stream_without_an_end_is_not_a_complete_reply(page):
    W.mode['chat'] = 'truncate'
    send(page)
    wait_text(page, '#thread', 'incomplete')


@test
def failed_reply_shows_the_message_and_one_retry(page):
    W.mode['chat'] = 'fail'
    send(page)
    wait_text(page, '#thread', 'out of device memory')
    assert '{"error"' not in text_of(page, '#thread')
    W.mode['chat'] = 'ok'
    page.get_by_role('button', name='Retry', exact=True).click()
    wait_text(page, '#thread', 'hello')
    assert W.count('POST', '/chat/completions') == 2


@test
def double_activation_of_regenerate_sends_once(page):
    send(page)
    wait_text(page, '#thread', 'hello')
    page.evaluate('(() => { const b = document.querySelector(\'#thread [aria-label="Regenerate"]\'); b.click(); b.click(); })()')
    page.wait_for_timeout(800)
    assert W.count('POST', '/chat/completions') == 2


# ---------------- conversations ----------------
@test
def failed_save_is_visible_and_can_be_retried(page):
    W.mode['put'] = 'fail'
    send(page)
    wait_text(page, '#thread', 'hello')
    wait_text(page, '#notice', 'not saved on the server')
    assert page.locator('#thread .msg').count() == 2
    W.mode['put'] = 'ok'
    page.click('#notice button:has-text("Retry")')
    wait_until(lambda: W.chats and len(next(iter(W.chats.values()))['messages']) == 2)
    page.wait_for_function('!document.querySelector("#notice").textContent.includes("not saved")')


@test
def failed_delete_is_visible(page):
    send(page)
    wait_text(page, '#thread', 'hello')
    wait_until(lambda: W.chats)
    W.mode['delete'] = 'fail'
    page.locator('#chatList [aria-label="Delete chat"]').first.click()
    wait_text(page, '#notice', 'not deleted')
    assert W.chats


@test
def saves_of_one_chat_reach_the_server_in_order(page):
    W.mode['put'] = 'slow-first'
    send(page)
    wait_text(page, '#thread', 'hello')
    wait_until(lambda: W.count('PUT', '/chats/') >= 2)
    page.wait_for_timeout(1200)
    assert next(iter(W.chats.values()))['messages'][-1]['content'] == 'hello', 'an older save arrived last'


@test
def chat_deleted_while_the_list_loads_does_not_come_back(page):
    W.chats['old1'] = {'id': 'old1', 'title': 'old one', 'updated': 5, 'messages': [{'role': 'user', 'content': 'x'}]}
    page.evaluate('localStorage.setItem("ocak_chats", JSON.stringify([%s]))' % json.dumps(W.chats['old1']))
    W.mode['list'] = 'hold'
    page.reload()
    page.locator('#chatList [aria-label="Delete chat"]').first.click()
    W.release.set()
    page.wait_for_timeout(600)
    assert 'old one' not in text_of(page, '#chatList')


@test
def unreachable_history_is_reported(page):
    W.mode['list'] = 'fail'
    page.reload()
    wait_text(page, '#notice', 'Could not load')
    W.mode['list'] = 'ok'
    W.chats['s1'] = {'id': 's1', 'title': 'from server', 'updated': 5, 'messages': [{'role': 'user', 'content': 'x'}]}
    page.click('#notice button:has-text("Retry")')
    wait_text(page, '#chatList', 'from server')


@test
def full_browser_storage_is_reported_and_keeps_the_conversation(page):
    page.evaluate('(() => { Storage.prototype.setItem = () => { throw new DOMException("full", "QuotaExceededError"); }; })()')
    send(page)
    wait_text(page, '#thread', 'hello')
    wait_text(page, '#notice', 'browser storage')


# ---------------- metrics ----------------
@test
def absent_readings_show_as_unknown_and_zero_as_zero(page):
    dash(page)
    wait_text(page, '#pwr', '0 W')
    W.gpu.update(power_watts=None, temp_celsius=None, vram_used_bytes=None)
    W.set('beta', residency='warm_sleep')   # the rest of the dashboard must keep updating
    wait_text(page, '#pwr', 'n/a')
    wait_text(page, '#vram', 'n/a')
    wait_text(page, '#models', 'Unloaded')
    assert 'NaN' not in text_of(page, '#dashView')


@test
def effective_settings_of_the_loaded_model_are_shown_when_given(page):
    dash(page)
    assert 'Active' not in text_of(page, '#activeInfo')
    W.active = {'id': 'alpha', 'backend': 'vulkan', 'kv_format': 'q8', 'max_ctx': 4096, 'generating': False}
    wait_text(page, '#activeInfo', 'alpha · vulkan · KV q8 · ctx 4096')


@test
def observed_zero_tokens_are_not_replaced_by_an_estimate(page):
    W.mode['text'] = 'x' * 4000
    send(page, 'y' * 4000)
    wait_text(page, '#thread', 'xxxx')
    wait_text(page, '#thread .meta', '0 tok')
    assert not page.text_content('#ctxMeter').startswith('2'), page.text_content('#ctxMeter')


# ---------------- keyboard, names, contrast, untrusted text ----------------
@test
def a_conversation_opens_from_the_keyboard(page):
    for i, t in enumerate(['first chat', 'second chat']):
        W.chats[f'c{i}'] = {'id': f'c{i}', 'title': t, 'updated': 10 - i, 'messages': [{'role': 'user', 'content': 'body of ' + t}]}
    page.reload()
    wait_text(page, '#chatList', 'second chat')
    page.get_by_role('button', name='second chat', exact=True).focus()
    page.keyboard.press('Enter')
    wait_text(page, '#thread', 'body of second chat')
    assert page.evaluate('document.activeElement.textContent') == 'second chat'


@test
def a_conversation_is_renamed_with_f2_or_the_pencil(page):
    send(page)
    wait_text(page, '#thread', 'hello')
    for open_rename, title in ((lambda: (page.locator('#chatList button.t').focus(), page.keyboard.press('F2')), 'by key'),
                               (lambda: page.locator('#chatList [aria-label="Rename chat"]').click(), 'by pencil'),
                               (lambda: page.locator('#chatList button.t').dblclick(), 'by double click')):
        open_rename()
        page.get_by_label('Conversation title').fill(title)
        page.keyboard.press('Enter')
        wait_until(lambda: next(iter(W.chats.values()))['title'] == title)
        assert page.evaluate('document.activeElement.textContent') == title


@test
def closed_settings_are_out_of_reach_and_focus_returns(page):
    assert page.evaluate('(() => { const b = document.getElementById("drawerClose"); b.focus(); return document.activeElement === b })()') is False
    page.click('#settingsBtn')
    assert page.evaluate('document.getElementById("drawer").contains(document.activeElement)')
    for _ in range(40):
        page.keyboard.press('Tab')
        assert page.evaluate('document.activeElement === document.body || document.getElementById("drawer").contains(document.activeElement)')
    page.keyboard.press('Escape')
    assert page.evaluate('document.activeElement.id') == 'settingsBtn'


@test
def visible_controls_have_names(page):
    for tab in ('#tabChat', '#tabDash', '#tabDl'):
        page.click(tab)
        page.wait_for_timeout(200)
        unnamed = page.evaluate('''[...document.querySelectorAll('button, input:not([type=file]), textarea, select')]
          .filter(e => e.getClientRects().length && !e.closest('[inert]'))
          .filter(e => !(e.getAttribute('aria-label') || e.title || e.textContent.trim() || (e.labels && e.labels.length)))
          .map(e => e.outerHTML.slice(0, 90))''')
        assert not unnamed, unnamed


CONTRAST = '''() => {
  const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const lum = h => { const c = [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255).map(v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4); return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]; };
  const out = [];
  for (const fg of ['--fg', '--mut', '--faint', '--acc', '--ok', '--warn', '--err']) for (const bg of ['--bg', '--panel', '--card', '--elev']) {
    const [a, b] = [lum(css(fg)), lum(css(bg))].sort((x, y) => y - x);
    const r = (a + .05) / (b + .05); if (r < 4.5) out.push(fg + ' on ' + bg + ' ' + r.toFixed(2));
  }
  return out;
}'''


@test
def text_colours_meet_4_5_to_1_in_both_themes(page):
    for scheme in ('dark', 'light'):
        page.emulate_media(color_scheme=scheme)
        low = page.evaluate(CONTRAST)
        assert not low, (scheme, low)


@test
def untrusted_text_is_not_executed(page):
    W.models.append(model(XSS))
    W.chats['x'] = {'id': 'x', 'title': XSS, 'updated': 1, 'messages': [{'role': 'user', 'content': XSS}, {'role': 'assistant', 'content': XSS + ' [a](javascript:window.pwned=1)', 'model': XSS}]}
    W.mode['load'] = 'fail'
    page.reload()
    wait_text(page, '#chatList', 'onerror')
    page.locator('#chatList .chatItem .t').first.click()
    dash(page)
    btn(page, 'onerror', 'Load').click()
    page.wait_for_timeout(500)
    assert page.evaluate('window.pwned') is None
    assert page.locator('a[href^="javascript"]').count() == 0


def main():
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    server.handle_error = lambda *a: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{server.server_port}/ui'
    failed = 0
    chosen = [t for t in TESTS if len(sys.argv) < 2 or any(a in t.__name__ for a in sys.argv[1:])]
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get('POLARIS_CHROMIUM'), args=['--disable-gpu'])
        print('Chromium', browser.version, 'UI', UI)
        for t in chosen:
            W.release.set() if hasattr(W, 'release') else None
            W.reset()
            context = browser.new_context()
            page = context.new_page()
            page.set_default_timeout(3000)
            errors = []
            page.on('pageerror', lambda e: errors.append(str(e)))
            try:
                page.goto(url)
                page.wait_for_function('document.getElementById("modelName").textContent === "alpha"')
                t(page)
                assert not errors, errors
                print('ok  ', t.__name__, flush=True)
            except Exception as e:
                failed += 1
                traceback.print_exc()
                print('FAIL', t.__name__, '-', (str(e) or traceback.format_exc()).split('\n')[0][:170], flush=True)
            context.close()
        browser.close()
    print(f'{len(chosen) - failed} passed, {failed} failed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
