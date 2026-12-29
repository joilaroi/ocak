// Execute the embedded production function, with a stub network and DOM.
const { readFileSync } = require('node:fs');
const { runInNewContext } = require('node:vm');
const assert = require('node:assert/strict');
const html = readFileSync(__dirname + '/../crates/ocak-server/src/ui.html', 'utf8');
const src = html.slice(html.indexOf('async function loadServerChats()'), html.indexOf('function saveChats('));
const chat = (id, updated) => ({id, updated, messages:[{}]});
const many = (n, offset=0) => Array.from({length:n}, (_,i)=>chat('c'+(offset+i),offset+i));
async function run(chats, remote, source=src) {
  const sent = [], noop = ()=>{};
  const scope = {chats, current:()=>true, authHeaders:noop, saveChats:noop, renderList:noop,
    renderThread:noop, renderContextMeter:noop, syncChatToServer:c=>sent.push(c.id),
    fetch:async()=>({ok:true,json:async()=>remote})};
  await runInNewContext(source + '\nloadServerChats()',scope);
  return {sent, kept: Array.from(scope.chats,c=>c.id)};
}
(async()=>{
  for (const n of [199,200,201]) {
    const {sent,kept}=await run([chat('old',0)],many(n,1));
    assert.deepEqual(sent,n===199?['old']:[]);
    assert.equal(kept.length,200);
  }
  const trial=source=>run([...many(25),...many(27,400)],many(180,100),source);
  const expected=many(25,400).map(c=>c.id);
  assert.deepEqual((await trial(src)).sent,expected);
  assert.deepEqual((await run([chat('X',3)], [chat('X',2), chat('X',4)])).sent,[]);
  assert.deepEqual((await run([chat('X',3)], [chat('X',2), chat('X',1)])).sent,['X']);
  assert.deepEqual((await run([chat('X',3)], [chat('X',3)])).sent,[]);
  const start=src.indexOf('    const survivors =');
  const end=src.lastIndexOf('  } catch');
  assert(start>0 && end>start);
  for (const mutant of ['toPush.slice(0, 25)','toPush.slice(0, 25).filter(c=>chats.includes(c))']) {
    const js=src.slice(0,start)+'    for (const c of '+mutant+') syncChatToServer(c);\n'+src.slice(end);
    const out=await trial(js);
    assert.deepEqual(out.sent,mutant.startsWith('toPush.slice(0, 25).')?[]:many(25).map(c=>c.id));
    assert.notDeepEqual(out.sent,expected);
    console.log('mutant detected',mutant);
  }
  console.log('PASS production loadServerChats, 7 scenarios, 2 mutants');
})().catch(e=>{ console.error(e);process.exitCode=1; });

