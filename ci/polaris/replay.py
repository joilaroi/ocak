"""Reapply the series in a disposable tree. Never update any branch."""
import argparse, json, pathlib, re, subprocess, sys, tempfile

here = pathlib.Path(__file__).resolve().parent
root = here.parents[1]
def git(*args, cwd=root, check=True):
    return subprocess.run(['git','-c','user.name=Polaris replay','-c','user.email=replay@invalid',
        '-c','commit.gpgSign=false','-c','rerere.enabled=false',*args],
        cwd=cwd, text=True, encoding='utf8', errors='replace', capture_output=True, check=check)
def read(*a, **kw):
    return git(*a, **kw).stdout.strip()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', help='full upstream commit already fetched')
    parser.add_argument('--report', default='replay.json')
    parser.add_argument('--check',choices=['normal','polaris-fp32'])
    args = parser.parse_args()
    data = json.loads((here/'series.json').read_text())
    base = data['base']
    target = args.target or base
    if not re.fullmatch('[a-f0-9]{40}',target) or read('cat-file','-t',target)!='commit':
        sys.exit('Expected a local commit SHA')
    if read('rev-parse',base+'^{tree}')!=data['base_tree']:
        sys.exit('Base tree mismatch')
    patches = data['patches']
    prev = base
    ids = set()
    commits=read('rev-list','--reverse',base+'..HEAD').splitlines()
    def reject(message):
        data.update(complete=False,error=message,target=target)
        pathlib.Path(args.report).write_text(json.dumps(data,indent=2)+'\n')
        sys.exit(message)
    if len(commits)!=len(patches):
        reject(f'Series length mismatch: {len(commits)} commits, {len(patches)} entries')
    for item, rev in zip(patches,commits,strict=True):
        title = read('show','-s','--format=%s',rev)
        if (read('show','-s','--format=%P',rev)!=prev or not title.startswith(item.get('subject_prefix',item['id'])+' ')
            or item['id'] in ids or not ids.issuperset(item['requires'])):
            reject('Invalid series at '+rev)
        item.update(commit=rev, subject=title, tree=read('rev-parse',rev+'^{tree}'))
        ids.add(item['id'])
        prev=rev
    data.update(target=target,head=prev)
    failed=set()
    with tempfile.TemporaryDirectory() as tmp:
        path=pathlib.Path(tmp)/'trial'
        git('worktree','add','--detach',str(path),target)
        try:
            for item in patches:
                key=item['id']
                deps=sorted(failed.intersection(item['requires']))
                if deps:
                    item.update(status='blocked', blocked_by=deps)
                else:
                    res=git('cherry-pick',item['commit'],cwd=path,check=False)
                    if res.returncode:
                        files=read('diff','--name-only','--diff-filter=U',cwd=path).splitlines()
                        pending=read('rev-parse','--verify','CHERRY_PICK_HEAD',cwd=path,check=False)
                        state='conflict' if files else ('check-equivalence' if pending and not read('status','--porcelain',cwd=path) else 'error')
                        item.update(status=state,files=files,error=res.stderr[-1600:])
                        if pending:
                            git('cherry-pick','--abort',cwd=path)
                        if read('status','--porcelain',cwd=path):
                            sys.exit('Unexpected dirty trial')
                    else:
                        tree=read('rev-parse','HEAD^{tree}',cwd=path)
                        item.update(status='applied' if target!=base or tree==item['tree'] else 'tree-mismatch', replay_tree=tree)
                if item['status']!='applied':
                    failed.add(key)
                print(key,item['status'],item.get('files',deps),flush=True)
            data['complete']=not failed
            if target!=base:
                data['range_diff']=read('range-diff','--no-color','--no-patch',base+'..'+prev,target+'..HEAD',cwd=path,check=False)
            if args.check and not failed:
                result=subprocess.run([sys.executable,str(here/'check.py'),args.check],cwd=path)
                data.update(profile=args.check,check_exit=result.returncode)
                if result.returncode:
                    failed.add('regression')
                    data['complete']=False
        finally:
            pathlib.Path(args.report).write_text(json.dumps(data,indent=2)+'\n')
            git('worktree','remove','--force',str(path))
    return int(bool(failed))

if __name__=='__main__':
    sys.exit(main())
