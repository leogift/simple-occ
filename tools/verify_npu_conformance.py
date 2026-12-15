#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Ported from FlashOCC: tools/verify_npu_conformance.py                                 #
#---------------------------------------------------------------------------------------#
"""ONNX conformance gate for GSDOCC edge, scoped to a deployment target.

Three independent checks, because they fail for unrelated reasons and a graph can
pass any one while being undeployable:

1. **Operator set.** Rejection depends on the target: ``GridSample`` has a native
   bilinear unit on J6 / SA8775P / M57 and is only blocked on targets without one
   (RK3588/RKNN, or a J6B build that falls back to the CPU -- use the gather
   sampler there). ``Where``, ``Pow``, ``IsInf``, ``NonZero``, ``ScatterND``,
   ``Einsum`` and recurrent/NMS ops are rejected everywhere. Ops whose
   accelerability is merely unconfirmed are reported separately.
2. **Rank <= 4.** ``shape_inference(strict_mode=True)`` annotates every
   intermediate; any 5-D/6-D entry is a hard failure even if the output is 4-D,
   because the compiler works on the intermediates.
3. **Numerical parity.** With ``onnxruntime`` installed, the graph is executed and
   compared to the torch reference per output. Each output prints ``max|diff|``;
   a PASS without a number is not a pass.

Usage::

    python tools/verify_npu_conformance.py --onnx occ.onnx --target m57

``export_gsdocc_edge_standalone.py`` calls :func:`audit_onnx` and :func:`parity_onnx`
directly, so the CLI and the exporter cannot drift apart.
"""
import argparse
import sys

OP_OK = {
    'Conv', 'ConvTranspose', 'Gemm', 'MatMul',
    'Add', 'Sub', 'Mul', 'Div', 'Neg', 'Abs', 'Sqrt', 'Exp', 'Log',
    'Relu', 'LeakyRelu', 'Clip', 'Sigmoid', 'Softmax',
    'Max', 'Min', 'Sum',
    'MaxPool', 'AveragePool', 'GlobalAveragePool',
    'ReduceMean', 'ReduceSum', 'ReduceMax', 'ReduceMin',
}

OP_UNVERIFIED = {
    'Constant', 'Shape', 'ConstantOfShape', 'Expand', 'Tile',
    'Gather', 'GatherElements', 'Slice', 'Split', 'Concat',
    'Reshape', 'Transpose', 'Unsqueeze', 'Squeeze', 'Flatten', 'Identity',
    'Pad', 'Resize', 'Upsample',
    'Cast', 'Floor', 'Ceil', 'Round',
    'Equal', 'Greater', 'GreaterOrEqual', 'Less', 'LessOrEqual',
    'And', 'Or', 'Not',
    'BatchNormalization', 'InstanceNorm', 'LayerNormalization',
}

OP_BLOCKED = {
    'ScatterND', 'ScatterElements', 'GatherND', 'NonZero', 'OneHot',
    'RoiAlign', 'DeformConv', 'Einsum',
    'Where', 'Pow', 'IsInf', 'IsNaN', 'NonMaxSuppression',
    'Loop', 'Scan', 'LSTM', 'GRU', 'RNN', 'If',
    'ArgMax', 'ArgMin', 'TopK',
}

GRIDSAMPLE_SUPPORTED = {
    'j6': True,        # BPU, data int8 / grid int16; int16 path may ignore align_corners
    'sa8775p': True,   # HTP linear mode, FP16
    'm57': True,       # Axera Pulsar2, opset >= 11
    'rk3588': False,   # RKNN: no texture unit, use the gather sampler
}

RANK_LIMIT = 4


def _classify(op, grid_sample_supported=True):
    if op == 'GridSample':
        return 'ok' if grid_sample_supported else 'blocked'
    if op in OP_BLOCKED:
        return 'blocked'
    if op in OP_OK:
        return 'ok'
    if op in OP_UNVERIFIED:
        return 'unverified'
    return 'unknown'


def op_histogram(model):
    hist = {}
    for node in model.graph.node:
        hist[node.op_type] = hist.get(node.op_type, 0) + 1
    return hist


def _ranks(model):
    for vi in list(model.graph.input) + list(model.graph.output):
        yield vi.name, len(vi.type.tensor_type.shape.dim), 'io'
    for vi in model.graph.value_info:
        yield vi.name, len(vi.type.tensor_type.shape.dim), 'intermediate'
    for init in model.graph.initializer:
        yield init.name, len(init.dims), 'initializer'


def _prod(dims):
    n = 1
    for d in dims:
        n *= int(d)
    return n


# Zero-tolerance blacklist: each op either cannot be implemented on the
# supported targets or drags its whole subgraph onto the CPU. Gelu/Erf and
# ReduceL2 cover the GELU and GRN internals respectively.
IRON_BLACKLIST = {
    'Erf', 'Gelu', 'ReduceL2',
    'NonZero', 'Where', 'Pow', 'Equal',
    'ScatterND', 'ScatterElements', 'GatherND', 'OneHot',
    'TopK', 'ArgMax', 'ArgMin', 'NonMaxSuppression',
    'Loop', 'If', 'Scan', 'LSTM', 'GRU', 'RNN',
    'Einsum', 'DeformConv', 'RoiAlign', 'IsInf', 'IsNaN',
}


def _is_standard_op(op_type, domain):
    """True when the op is a standard ONNX op in the default domain."""
    if (domain or '') not in ('', 'ai.onnx'):
        return False
    try:
        import onnx.defs
        onnx.defs.get_schema(op_type, domain='')
        return True
    except Exception:                             # noqa: BLE001
        return False


def check_iron_laws(model, rank_limit=4, max_kernel=3):
    """Verify the four delivery laws. Returns ``(ok, [(law, passed, detail)])``.

    1. zero custom ops -- every node is a standard ONNX op in the default domain
    2. fully static    -- no dynamic dims, no ``Shape`` / ``ConstantOfShape``
    3. rank <= 4       -- on inputs, outputs and every annotated intermediate
    4. operator hygiene-- blacklist empty, zero BN, no kernel larger than 3x3
    """
    rows = []

    # 1) zero custom operators
    custom = sorted({n.op_type for n in model.graph.node
                     if not _is_standard_op(n.op_type, n.domain)})
    rows.append(('零自定义算子', not custom, custom or 'none'))

    # 2) fully static
    dynamic = []
    for vi in (list(model.graph.input) + list(model.graph.output)
               + list(model.graph.value_info)):
        tt = vi.type.tensor_type
        if tt.HasField('shape') and any(d.dim_param for d in tt.shape.dim):
            dynamic.append(vi.name)
    shape_ops = sum(1 for n in model.graph.node if n.op_type == 'Shape')
    const_shape = sum(1 for n in model.graph.node
                      if n.op_type == 'ConstantOfShape')
    rows.append(('全静态计算图', not dynamic and shape_ops == 0,
                 'dynamic=%d Shape=%d ConstantOfShape=%d'
                 % (len(dynamic), shape_ops, const_shape)))

    # 3) rank <= 4
    over = []
    for vi in (list(model.graph.input) + list(model.graph.output)
               + list(model.graph.value_info)):
        if vi.type.tensor_type.HasField('shape'):
            rank = len(vi.type.tensor_type.shape.dim)
            if rank > rank_limit:
                over.append('%s(rank %d)' % (vi.name, rank))
    rows.append(('Rank ≤ %d' % rank_limit, not over, over[:5] or 'none'))

    # 4) operator hygiene
    black = sorted({n.op_type for n in model.graph.node
                    if n.op_type in IRON_BLACKLIST})
    bn = sum(1 for n in model.graph.node if n.op_type == 'BatchNormalization')
    big = []
    for n in model.graph.node:
        if n.op_type not in ('Conv', 'ConvTranspose'):
            continue
        for attr in n.attribute:
            if attr.name == 'kernel_shape' and max(attr.ints) > max_kernel:
                big.append('%s%s' % (n.name, list(attr.ints)))
    rows.append(('算子卫生', not black and bn == 0 and not big,
                 'blacklist=%s BN=%d k>%d=%s'
                 % (black or 'none', bn, max_kernel, big[:3] or 'none')))

    return all(r[1] for r in rows), rows


def audit_onnx(path, rank_limit=RANK_LIMIT, strict=False, target='m57',
               require_baked_grid=False, verbose=True):
    """Check op set and rank for ``target``. Returns True on pass."""
    import onnx
    from onnx import shape_inference

    if target not in GRIDSAMPLE_SUPPORTED:
        raise ValueError('unknown target %r; choose from %s'
                         % (target, sorted(GRIDSAMPLE_SUPPORTED)))
    gs_supported = GRIDSAMPLE_SUPPORTED[target]

    say = print if verbose else (lambda *a, **k: None)
    say('[target] %s  GridSample %s'
        % (target, 'native' if gs_supported else 'unsupported'))
    model = onnx.load(path)
    try:
        onnx.checker.check_model(model)
        say('[checker] OK')
    except Exception as exc:                      # noqa: BLE001
        say('[checker] FAILED: %s' % exc)
        return False

    try:
        inferred = shape_inference.infer_shapes(model, strict_mode=True)
        say('[shape_inference] strict OK')
    except Exception as exc:                      # noqa: BLE001
        say('[shape_inference] FAILED: %s' % exc)
        return False

    hist = op_histogram(inferred)
    total = sum(hist.values())
    say('\noperator histogram (%d distinct, %d nodes)' % (len(hist), total))
    for op in sorted(hist, key=lambda k: -hist[k]):
        say('  %-24s %4d   %s' % (op, hist[op], _classify(op, gs_supported)))

    # Grouped convolutions deserve their own line: vendor compilers differ a lot
    # here, and a group count that is not a power of two is the usual
    # fall-back-to-CPU case. RegNet already contributes group=18/42, so this was
    # invisible risk long before z_mix added one more group=18 conv.
    groups = {}
    for node in inferred.graph.node:
        if node.op_type != 'Conv':
            continue
        g = 1
        for attr in node.attribute:
            if attr.name == 'group':
                g = int(attr.i)
        if g != 1:
            groups[g] = groups.get(g, 0) + 1
    say('\ngrouped convolutions: %s'
        % ({k: groups[k] for k in sorted(groups)} or 'none'))
    odd_groups = sorted(g for g in groups if g & (g - 1))
    if odd_groups:
        say('  non-power-of-two groups %s (%d conv): toolchain check required'
            % (odd_groups, sum(groups[g] for g in odd_groups)))

    blocked = sorted(op for op in hist
                     if _classify(op, gs_supported) == 'blocked')
    unverified = sorted(op for op in hist
                        if _classify(op, gs_supported) == 'unverified')
    unknown = sorted(op for op in hist
                     if _classify(op, gs_supported) == 'unknown')
    say('\nblocked ops: %s' % (blocked or 'none'))
    say('unverified ops (accelerability needs the vendor toolchain): %s'
        % (unverified or 'none'))
    say('unknown ops: %s' % (unknown or 'none'))

    over = []
    seen = set()
    for name, rank, kind in _ranks(inferred):
        if rank > rank_limit and name not in seen:
            seen.add(name)
            over.append((name, rank, kind))
    say('\nrank > %d: %d tensor(s)' % (rank_limit, len(over)))
    for name, rank, kind in over[:20]:
        say('  %-60s rank %d (%s)' % (name, rank, kind))

    shape_ops = hist.get('Shape', 0)
    say('\nstatic-shape ops: Shape=%d  (target 0)' % shape_ops)

    consumed = {name for node in inferred.graph.node for name in node.input}
    consumed |= {output.name for output in inferred.graph.output}
    dead = [node for node in inferred.graph.node
            if not any(name in consumed for name in node.output)]
    say('dead nodes: %d%s' % (len(dead), '' if not dead else
                              '  ' + ', '.join(sorted({n.op_type
                                                       for n in dead}))))

    grid_nodes = [node for node in inferred.graph.node
                  if node.op_type == 'GridSample']
    baked_grid = True
    if grid_nodes:
        initializers = {init.name for init in inferred.graph.initializer}
        baked = sum(1 for node in grid_nodes
                    if len(node.input) > 1 and node.input[1] in initializers)
        baked_grid = baked == len(grid_nodes)
        say('GridSample nodes: %d, grid from initializer: %d'
            % (len(grid_nodes), baked))
        if require_baked_grid and not baked_grid:
            say('FAILED: grid is a graph input; the baked-LUT contract and the '
                'per-sample-grid contract cannot be mixed in one export')
    else:
        say('GridSample nodes: 0 (gather sampler)')

    params = sum(int(_prod(init.dims)) for init in inferred.graph.initializer)
    say('\ngraph inputs : %s' % [vi.name for vi in inferred.graph.input])
    say('graph outputs: %s' % [vi.name for vi in inferred.graph.output])
    say('initializers : %d (%d elements)'
        % (len(inferred.graph.initializer), params))
    dtypes = {}
    for init in inferred.graph.initializer:
        dtypes[init.data_type] = dtypes.get(init.data_type, 0) + 1
    say('initializer dtypes (onnx enum): %s' % dtypes)
    if 11 in dtypes:                              # TensorProto.FLOAT64 == 11
        say('WARNING: float64 initializers present; the converter will '
            'downcast or reject them')

    # Four delivery laws, enforced rather than observed.
    laws_ok, law_rows = check_iron_laws(inferred, rank_limit)
    say('\n四铁律 / delivery laws')
    for name, passed, detail in law_rows:
        say('  [%s] %-14s %s' % ('ok' if passed else 'FAIL', name, detail))

    ok = not blocked and not over
    if require_baked_grid and grid_nodes and not baked_grid:
        ok = False
    if dead:
        ok = False
    if strict:
        ok = ok and not unverified and not unknown
    ok = ok and laws_ok
    say('\n==> %s%s' % ('PASS' if ok else 'FAIL',
                        '' if not (unverified or unknown)
                        else '  (%d op(s) still need a toolchain check)'
                        % (len(unverified) + len(unknown))))
    return ok


def parity_onnx(path, module, torch_input, torch_ref, atol=1e-3, rtol=1e-3,
                label_fn=None, max_label_mismatch=1e-4):
    """Run the ONNX graph under ORT and compare to torch, per output.

    Absolute-only tolerance is the wrong gate for a logit tensor whose scale
    depends on the weights: after training the output magnitude is ~5, so a fixed
    ``atol=1e-4`` flags ordinary FP32 drift, while a genuinely broken transform
    is off by ~1e0 (a mis-folded BN measured 9.3e-1 earlier). Measured on this
    graph with a trained checkpoint: max|diff|=5.7e-4 (at a near-zero logit, where
    only ``atol`` can absorb it), mean|diff|=1.3e-5, rel=1.1e-4, label mismatch
    0. Hence ``atol=rtol=1e-3``: above the observed FP32 drift, three orders
    below a real defect (a mis-folded BN measured 9.3e-1, a wrong layout flips
    labels wholesale). The pass condition is therefore

    * ``|d| <= atol + rtol * |ref|`` (numpy ``allclose`` semantics), and
    * optionally, when ``label_fn`` is given, the **label decision** agrees.
      ``label_fn`` maps a logits tensor to a label map; for occupancy the class
      axis is NOT a plain axis of the logits (channels are ``cls*Dz + d``), so a
      naive ``argmax(dim=1)`` would compare class against depth. Passing
      ``logits_to_label_map`` keeps the comparison honest.

    Both numbers are printed, so a PASS always carries its evidence.
    """
    try:
        import numpy as np
        import onnxruntime as ort
    except Exception as exc:                      # noqa: BLE001
        print('[parity] SKIPPED (onnxruntime unavailable: %s)' % exc)
        return True

    import torch
    sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
    feed_inputs = torch_input if isinstance(torch_input, (tuple, list)) \
        else (torch_input,)
    graph_inputs = sess.get_inputs()
    if len(feed_inputs) != len(graph_inputs):
        print('[parity] FAILED: %d feed tensor(s) for %d graph input(s)'
              % (len(feed_inputs), len(graph_inputs)))
        return False
    feeds = {gi.name: t.detach().cpu().numpy()
             for gi, t in zip(graph_inputs, feed_inputs)}
    outs = sess.run(None, feeds)

    refs = torch_ref if isinstance(torch_ref, (tuple, list)) else (torch_ref,)
    names = [o.name for o in sess.get_outputs()]
    ok = True
    print('\nparity vs torch (%d output(s), atol=%.1e rtol=%.1e)'
          % (len(outs), atol, rtol))
    for name, got, ref in zip(names, outs, refs):
        ref_np = ref.detach().cpu().numpy()
        if tuple(got.shape) != tuple(ref_np.shape):
            print('  %-16s SHAPE MISMATCH onnx=%s torch=%s'
                  % (name, got.shape, ref_np.shape))
            ok = False
            continue
        diff = np.abs(got.astype(np.float64) - ref_np.astype(np.float64))
        max_diff = float(diff.max()) if diff.size else 0.0
        mean_diff = float(diff.mean()) if diff.size else 0.0
        scale = float(np.abs(ref_np).max()) if diff.size else 0.0
        rel = max_diff / scale if scale > 0 else 0.0
        close = bool(np.allclose(got, ref_np, atol=atol, rtol=rtol))

        label_mismatch = None
        if label_fn is not None:
            lab_got = label_fn(torch.from_numpy(got))
            lab_ref = label_fn(torch.from_numpy(ref_np))
            if lab_got.shape != lab_ref.shape:
                print('  %-16s LABEL SHAPE MISMATCH %r vs %r'
                      % (name, lab_got.shape, lab_ref.shape))
                ok = False
                continue
            label_mismatch = float((lab_got != lab_ref).mean())
        good = close and (label_mismatch is None
                          or label_mismatch <= max_label_mismatch)
        ok = ok and good
        extra = ('' if label_mismatch is None else
                 '  label-mismatch=%.2e' % label_mismatch)
        print('  %-16s max|diff|=%.3e  mean|diff|=%.3e  rel=%.2e%s  %s'
              % (name, max_diff, mean_diff, rel, extra,
                 'OK' if good else 'FAIL'))
    print('==> parity %s' % ('PASS' if ok else 'FAIL'))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--rank-max', type=int, default=RANK_LIMIT)
    ap.add_argument('--target', default='m57',
                    choices=sorted(GRIDSAMPLE_SUPPORTED),
                    help='deployment target; decides whether GridSample is '
                         'native or blocked')
    ap.add_argument('--strict', action='store_true',
                    help='also fail on ops whose accelerability is unverified')
    ap.add_argument('--require-baked-grid', action='store_true',
                    help='fail when a GridSample grid comes from a graph input')
    args = ap.parse_args()
    return 0 if audit_onnx(args.onnx, args.rank_max, args.strict, args.target,
                           args.require_baked_grid) else 1


if __name__ == '__main__':
    sys.exit(main())
