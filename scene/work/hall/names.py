"""静态查：函数里用到但没定义的全局名字"""
import ast, sys, builtins
src = open(sys.argv[1]).read(); tree = ast.parse(src); top = set(dir(builtins))
for n in tree.body:
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)): top.add(n.name)
    elif isinstance(n, ast.Assign):
        for t in n.targets: top |= {x.id for x in ast.walk(t) if isinstance(x, ast.Name)}
top |= set("bpy bmesh math random os sys np Vector Matrix Euler Quaternion noise ROOT TEX MODEL OWN coll link place parent empty mesh_obj from_bm bevel box jitter warp lathe tube catenary grid solidify subsurf dup join import_model scatter mats M NT pbr plain picture cloth leaf".split())
bad = {}
for f in tree.body:
    if isinstance(f, (ast.FunctionDef, ast.Lambda)) and isinstance(f, ast.FunctionDef):
        loc = {a.arg for g in ast.walk(f) if isinstance(g, (ast.FunctionDef, ast.Lambda)) for a in g.args.args + g.args.kwonlyargs + ([g.args.vararg] if g.args.vararg else []) + ([g.args.kwarg] if g.args.kwarg else [])}
        loc |= {n.id for n in ast.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))} | {g.name for g in ast.walk(f) if isinstance(g, ast.FunctionDef)} | {a.asname or a.name for n in ast.walk(f) if isinstance(n, (ast.ImportFrom, ast.Import)) for a in n.names}
        for n in ast.walk(f):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in top and n.id not in loc: bad.setdefault(n.id, set()).add(f.name)
print('undefined:', {k: sorted(v)[:4] for k, v in bad.items()} or 'none'); sys.exit(1 if bad else 0)
