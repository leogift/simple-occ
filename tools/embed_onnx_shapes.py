#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Embed static shape info into an ONNX graph (value_info for every tensor).            #
#---------------------------------------------------------------------------------------#
"""Run ONNX shape inference and save the inferred graph back in place.

An edge-NPU compiler needs a static shape on every intermediate tensor, not just
the graph I/O. ``torch.onnx.export`` leaves most intermediates unannotated, so
``value_info`` is sparse. This tool runs ``onnx.shape_inference.infer_shapes``
and writes the result, so the annotation ships inside the .onnx file.

``strict_mode=True`` first (fails loudly on an op it cannot type -- itself a
diagnostic); on failure it falls back to non-strict so the graph is still
annotated, and reports that the strict gate did not pass.

Usage::

    python tools/embed_onnx_shapes.py graph.onnx            # in place
    python tools/embed_onnx_shapes.py in.onnx out.onnx
    python tools/embed_onnx_shapes.py graph.onnx --strict    # fail on dynamic
"""
import argparse
import sys


def _shape_stats(model):
    """Return (static, dynamic, unranked) counts over ``value_info``."""
    static = dynamic = unranked = 0
    for vi in model.graph.value_info:
        tt = vi.type.tensor_type
        if not tt.HasField('shape'):
            unranked += 1
            continue
        if any(d.dim_param for d in tt.shape.dim):
            dynamic += 1
        else:
            static += 1
    return static, dynamic, unranked


def _rank_stats(model, limit=4):
    over = []
    seen = set()
    sources = list(model.graph.input) + list(model.graph.output) \
        + list(model.graph.value_info)
    for vi in sources:
        if vi.name in seen:
            continue
        seen.add(vi.name)
        rank = len(vi.type.tensor_type.shape.dim) \
            if vi.type.tensor_type.HasField('shape') else 0
        if rank > limit:
            over.append((vi.name, rank))
    return over


def embed_shapes(src, dst=None, strict_gate=True, rank_limit=4, verbose=True):
    """Infer shapes, save to ``dst`` (or in place), print stats. Returns dict."""
    import onnx
    from onnx import shape_inference

    say = print if verbose else (lambda *a, **k: None)
    model = onnx.load(src)

    strict_ok = True
    try:
        inferred = shape_inference.infer_shapes(model, strict_mode=True)
        say('[shape_inference] strict OK')
    except Exception as exc:                      # noqa: BLE001
        strict_ok = False
        say('[shape_inference] strict FAILED: %s' % exc)
        say('[shape_inference] falling back to non-strict')
        inferred = shape_inference.infer_shapes(model, strict_mode=False)

    out = dst or src
    onnx.save(inferred, out)

    static, dynamic, unranked = _shape_stats(inferred)
    over = _rank_stats(inferred, rank_limit)
    say('value_info: static=%d dynamic=%d unranked=%d' %
        (static, dynamic, unranked))
    say('rank > %d: %d tensor(s)%s'
        % (rank_limit, len(over),
           '' if not over else '  ' + ', '.join('%s(rank %d)'
                                                % (n, r) for n, r in over[:10])))
    say('saved: %s' % out)

    bad = dynamic or unranked or over or (strict_gate and not strict_ok)
    say('==> %s' % ('FAIL' if bad else 'PASS'))
    return dict(strict_ok=strict_ok, static=static, dynamic=dynamic,
                unranked=unranked, over_rank=over, ok=not bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('src')
    ap.add_argument('dst', nargs='?', default=None)
    ap.add_argument('--strict', action='store_true',
                    help='fail when strict inference does not pass')
    ap.add_argument('--rank-max', type=int, default=4)
    args = ap.parse_args()
    res = embed_shapes(args.src, args.dst, strict_gate=args.strict,
                       rank_limit=args.rank_max)
    return 0 if res['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
