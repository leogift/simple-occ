#!/usr/bin/env python
# -*- coding: utf-8 -*-
#---------------------------------------------------------------------------------------#
# Negative-control probe for the four delivery laws.                                    #
#---------------------------------------------------------------------------------------#
"""Prove the gate can FAIL: one clean graph plus one violating graph per law.

A conformance check that only ever passes is worthless. This builds five tiny
ONNX models -- one that satisfies every law and four that each break exactly one
-- and asserts ``check_iron_laws`` accepts only the clean one.

Usage::

    python tools/probe_iron_laws.py
"""
import os
import sys

import onnx
from onnx import TensorProto, helper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from verify_npu_conformance import check_iron_laws  # noqa: E402


def _model(nodes, inputs, outputs, inits=None):
    graph = helper.make_graph(nodes, 'probe', inputs, outputs,
                              initializer=inits or [])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 16)])
    model.ir_version = 8
    return model


def _value(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def clean_model():
    nodes = [helper.make_node('Relu', ['x'], ['y'])]
    return _model(nodes, [_value('x', [1, 4, 8, 8])], [_value('y', [1, 4, 8, 8])])


def custom_op_model():
    nodes = [helper.make_node('MyFancyOp', ['x'], ['y'], domain='com.example')]
    return _model(nodes, [_value('x', [1, 4, 8, 8])], [_value('y', [1, 4, 8, 8])])


def dynamic_model():
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, ['batch', 4, 8, 8])
    nodes = [helper.make_node('Relu', ['x'], ['y'])]
    return _model(nodes, [x], [_value('y', [1, 4, 8, 8])])


def rank5_model():
    x = _value('x', [1, 2, 3, 4, 5])
    nodes = [helper.make_node('Relu', ['x'], ['y'])]
    return _model(nodes, [x], [_value('y', [1, 2, 3, 4, 5])])


def hygiene_model():
    # Conv with a 5x5 kernel + BatchNormalization + Where: three hygiene breaks.
    w = helper.make_tensor('w', TensorProto.FLOAT, [4, 4, 5, 5],
                           [0.0] * (4 * 4 * 5 * 5))
    scale = helper.make_tensor('s', TensorProto.FLOAT, [4], [1.0] * 4)
    bias = helper.make_tensor('b', TensorProto.FLOAT, [4], [0.0] * 4)
    mean = helper.make_tensor('m', TensorProto.FLOAT, [4], [0.0] * 4)
    var = helper.make_tensor('v', TensorProto.FLOAT, [4], [1.0] * 4)
    cond = helper.make_tensor('c', TensorProto.BOOL, [1], [True])
    nodes = [
        helper.make_node('Conv', ['x', 'w'], ['c1'],
                         kernel_shape=[5, 5], pads=[2, 2, 2, 2]),
        helper.make_node('BatchNormalization', ['c1', 's', 'b', 'm', 'v'], ['c2']),
        helper.make_node('Where', ['c', 'c2', 'c2'], ['y']),
    ]
    return _model(nodes, [_value('x', [1, 4, 8, 8])], [_value('y', [1, 4, 8, 8])],
                  inits=[w, scale, bias, mean, var, cond])


def main():
    cases = [
        ('clean', clean_model(), True),
        ('zero custom ops', custom_op_model(), False),
        ('fully static', dynamic_model(), False),
        ('rank <= 4', rank5_model(), False),
        ('operator hygiene', hygiene_model(), False),
    ]
    ok = True
    for name, model, expect in cases:
        passed, rows = check_iron_laws(model)
        good = (passed == expect)
        ok = ok and good
        failed_laws = [r[0] for r in rows if not r[1]]
        print('%-20s expected=%-5s got=%-5s  %s%s'
              % (name, expect, passed, 'OK' if good else 'FAIL',
                 '' if not failed_laws else '  violated: %s' % failed_laws))
    print('==> %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
