#conftest: регистрация кастомных классов для pickle-совместимости (как в api.py)
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import onnx_pipeline_3_  # noqa: E402

for cls_name in ['OneHotFeatureEncoder', 'CustomScaler', 'FeaturePipeline']:
    if hasattr(onnx_pipeline_3_, cls_name):
        setattr(sys.modules['__main__'], cls_name, getattr(onnx_pipeline_3_, cls_name))
        setattr(sys.modules['builtins'], cls_name, getattr(onnx_pipeline_3_, cls_name))

from test.feature_encoder import OneHotFeatureEncoder  # noqa: E402

setattr(sys.modules['__main__'], 'OneHotFeatureEncoder', OneHotFeatureEncoder)
setattr(sys.modules['builtins'], 'OneHotFeatureEncoder', OneHotFeatureEncoder)
