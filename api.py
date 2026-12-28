#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#импорт стандартных библиотек и настройка окружения
import sys
import os

#регистрация кастомных классов для совместимости с pickle при загрузке моделей
def _register_pickle_classes():
    """Регистрируем кастомные классы для совместимости с pickle"""
    try:
        import onnx_pipeline_3_
        for cls_name in ['OneHotFeatureEncoder', 'CustomScaler', 'FeaturePipeline']:
            if hasattr(onnx_pipeline_3_, cls_name):
                setattr(sys.modules['__main__'], cls_name, getattr(onnx_pipeline_3_, cls_name))
                setattr(sys.modules['builtins'], cls_name, getattr(onnx_pipeline_3_, cls_name))
    except ImportError as e:
        print(f"[WARN] Could not register pickle classes: {e}", file=sys.stderr)

#вызов регистрации ДО импорта моделей
_register_pickle_classes()

#защита от падений на консолях с не-UTF8 кодировкой (Windows cp1251 и т.п.)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        try:
            _stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

#импорт сторонних библиотек для асинхронности, работы с данными, ML и FastAPI
import asyncio
import json
import re
import threading
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from contextlib import asynccontextmanager
import pandas as pd
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from rank_bm25 import BM25Okapi
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from concurrent.futures import ThreadPoolExecutor
import psycopg2
from psycopg2.extras import RealDictCursor

#импорт сервиса фрода и енкодера признаков из внешнего модуля
from onnx_pipeline_3_ import OnnxFraudService, conn_params as DB_PARAMS
from test.feature_encoder import OneHotFeatureEncoder
from rag.service import RagService

#internal-токен для защиты ML API от прямых внешних вызовов (Go передаёт его в заголовке)
INTERNAL_API_TOKEN = os.getenv('INTERNAL_API_TOKEN', '')
#разрешённые источники CORS (веб-интерфейс Go)
CORS_ORIGINS = [o.strip() for o in os.getenv('CORS_ORIGINS', 'http://localhost:8083,http://127.0.0.1:8083').split(',') if o.strip()]
#whitelist моделей: загрузка произвольных путей запрещена (pickle = риск RCE)
ALLOWED_MODEL_FILES = {
    'fraud_model_v6.onnx', 'fraud_model_v6.cbm', 'catboost_v6.cbm',
    'fraud_model_v5.onnx', 'fraud_model_v5.cbm',
    'fraud_model_v4_27patterns.onnx', 'fraud_model_v4_27patterns.cbm',
    'Bert.onnx', 'model.onnx',
}

#глобальные переменные: пул потоков, сессии моделей, данные чата и BM25
_executor = ThreadPoolExecutor(max_workers=4)
_fraud_service: Optional[OnnxFraudService] = None
_fraud_session = None
_fraud_input_name = None
_chat_session = None
_chat_tokenizer = None
_chat_input_names = None
_qa_data = None
_qa_embeddings = None
_bm25_index = None
_qa_question_tokens = None
_qa_answer_tokens = None
_rag_service: Optional[RagService] = None
_rag_lock = threading.Lock()

#вспомогательная функция логирования в stderr
def _log(msg: str):
    print(msg, file=sys.stderr)

#pydantic-модели для строгой валидации входных признаков фрода
class FraudFeatures(BaseModel):
    account_age_days: int = 0
    total_purchases: int = 0
    total_returns: int = 0
    customer_return_rate: float = 0.0
    avg_order_amount: float = 0.0
    order_amount: float = 0.0
    items_in_order: int = 1
    discount_percent: float = 0.0
    payment_method_risk: float = 0.3
    amount_deviation: float = 0.0
    orders_last_30d: int = 0
    return_rate_30d: float = 0.0
    refund_velocity_30d: int = 0
    days_since_last_return: int = 999
    days_since_purchase: int = 0
    has_receipt: int = 1
    receipt_provided: int = 1
    tags_removed: int = 0
    missing_components: int = 0
    return_channel: str = "online"
    order_hour: int = 12
    high_value_flag: int = 0
    order_time_night: int = 0
    fast_return_flag: int = 0
    new_account_flag: int = 0
    first_order_discount_abuse: int = 0
    category: str = "Электроника"
    is_electronics: int = 1
    claimed_reason: str = "Брак"
    ip_velocity_24h: int = 0
    ip_velocity_7d: int = 0
    accounts_per_ip: int = 1
    accounts_per_phone: int = 1
    accounts_per_device: int = 1
    device_is_emulator: int = 0
    device_trust_score: float = 0.85
    ip_trust_score: float = 0.80
    address_match: int = 1
    device_new: int = 0
    promo_code_used: int = 0
    weekend_purchase: int = 0
    refund_velocity_7d: int = 0
    support_ticket_count_30d: int = 0
    review_count_30d: int = 0
    negative_review_cluster: int = 0
    shipping_region_risk: float = 0.3
    delivery_address_type: str = "home"
    distance_from_registration_city: float = 0.0
    card_bin_country_mismatch: int = 0
    chargeback_history_90d: int = 0
    threat_language_detected: int = 0
    legal_claim_threat: int = 0

#классы ответов для API эндпоинтов: предсказание фрода, чат, загрузка моделей
class FraudPredictionResponse(BaseModel):
    success: bool
    score: Optional[float] = None
    error: Optional[str] = None
    risk_level: Optional[str] = None
    recommendation: Optional[str] = None

class ChatRequest(BaseModel):
    message: str
    mode: str = Field("hybrid", description="Режим ответа: hybrid (BM25+эмбеддинги) или rag (retrieval + генерация)")

class ChatResponse(BaseModel):
    response: str
    mode: Optional[str] = None
    sources: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None

class LoadModelRequest(BaseModel):
    model_path: str
    model_type: str = "fraud"
    use_v4: bool = True

class FraudV4PredictionRequest(BaseModel):
    return_id: int = Field(..., description="ID возврата в БД")

#полный payload для предсказания фрода с расширенными полями
class FraudPayloadRequest(BaseModel):
    client_id: int = Field(..., description="ID клиента")
    order_id: int = Field(..., description="ID заказа")
    return_id: Optional[int] = Field(0, description="ID возврата (если есть)")
    account_age_days: int = 0
    total_orders: int = 0
    total_returns: int = 0
    global_return_rate: float = 0.0
    avg_order_amount: float = 0.0
    order_amount: float = 0.0
    items_count: int = 1
    discount_amount: float = 0.0
    payment_method: str = "card"
    order_timestamp: Optional[str] = None
    amount_deviation: float = 0.0
    orders_last_30d: int = 0
    product_category: str = "Electronics"
    is_electronics: bool = False
    shipping_region: str = "Moscow"
    region_risk_score: float = 0.3
    delivery_city: str = "Moscow"
    distance_from_registration_km: float = 0.0
    payment_card_bin: Optional[str] = None
    card_issuing_country: Optional[str] = None
    card_country_mismatch: bool = False
    delivery_address_type: str = "home"
    address_match_score: float = 1.0
    is_address_match: bool = True
    returns_last_30d: int = 0
    return_rate_last_30d: float = 0.0
    days_since_last_return: int = 999
    days_since_purchase: int = 0
    return_channel: str = "online"
    has_receipt: bool = True
    tags_removed: bool = False
    missing_components: bool = False
    claimed_reason: str = "Defective"
    tag_present: bool = True
    receipt_provided: bool = True
    has_damage: bool = False
    has_wear: bool = False
    return_reason: str = "Не подошел размер"

#расширенный ответ предсказания фрода v4 с детальной информацией
class FraudV4PredictionResponse(BaseModel):
    success: bool
    return_id: Optional[int] = None
    client_id: Optional[int] = None
    order_id: Optional[int] = None
    probability_fraud: Optional[float] = None
    anomaly_score: Optional[float] = None
    is_anomaly: Optional[bool] = None
    combined_score: Optional[float] = None
    decision: Optional[str] = None
    top_features: Optional[List[Dict[str, Any]]] = None
    model_version: Optional[str] = None
    timestamp: Optional[str] = None
    error: Optional[str] = None

class LoadModelResponse(BaseModel):
    success: bool
    error: Optional[str] = None

#функции загрузки моделей: v4 через OnnxFraudService и легаси через onnxruntime/catboost
def load_fraud_model_v4(onnx_path: str, metadata_path: str,
                        anomaly_scaler_path: str, anomaly_model_path: str,
                        db_connection_string: Optional[str] = None) -> Dict[str, Any]:
    global _fraud_service
    try:
        #проверка существования всех необходимых файлов моделей
        if not os.path.exists(onnx_path):
            return {'success': False, 'error': f'ONNX file not found: {onnx_path}'}
        if not os.path.exists(metadata_path):
            return {'success': False, 'error': f'Metadata file not found: {metadata_path}'}
        if not os.path.exists(anomaly_scaler_path):
            return {'success': False, 'error': f'Anomaly scaler not found: {anomaly_scaler_path}'}
        if not os.path.exists(anomaly_model_path):
            return {'success': False, 'error': f'Anomaly model not found: {anomaly_model_path}'}
        #инициализация сервиса фрода
        base_dir = os.path.dirname(onnx_path) or 'models'
        _fraud_service = OnnxFraudService(model_dir=base_dir)
        _log(f"[INFO] Fraud v4 model loaded via OnnxFraudService: {onnx_path}")
        return {'success': True}
    except Exception as e:
        _log(f"[ERROR] Fraud v4 load: {str(e)}")
        return {'success': False, 'error': str(e)}

def load_fraud_model_legacy(model_path: str) -> Dict[str, Any]:
    global _fraud_session, _fraud_input_name
    try:
        if not os.path.exists(model_path):
            return {'success': False, 'error': f'File not found: {model_path}'}
        #загрузка catboost модели если расширение .cbm
        if model_path.endswith('.cbm'):
            import catboost
            _fraud_session = catboost.CatBoostClassifier()
            _fraud_session.load_model(model_path)
            _fraud_input_name = 'cbm_native'
            _log(f"[INFO] Fraud CatBoost model loaded (CBM): {model_path}")
        else:
            #загрузка onnx модели через onnxruntime
            _fraud_session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            _fraud_input_name = _fraud_session.get_inputs()[0].name
            _log(f"[INFO] Fraud ONNX model loaded: {model_path}")
        return {'success': True}
    except Exception as e:
        _log(f"[ERROR] Fraud legacy load: {str(e)}")
        return {'success': False, 'error': str(e)}

#выбор стратегии загрузки модели с проверкой на git-lfs заглушки
def load_fraud_model(model_path: str, use_v4: bool = True) -> Dict[str, Any]:
    if use_v4 and model_path.endswith('.onnx'):
        try:
            with open(model_path, 'rb') as f:
                header = f.read(20)
                if b'git-lfs' in header or not header.startswith(b'\x08'):
                    _log(f"[WARN] {model_path} is not a valid ONNX file (Git LFS placeholder?), using legacy mode")
                    return load_fraud_model_legacy(model_path.replace('.onnx', '.cbm'))
        except Exception:
            pass
        base_dir = os.path.dirname(model_path) or 'models/v6'
        metadata_path = os.path.join(base_dir, 'metadata_v6.json')
        anomaly_scaler_path = os.path.join(base_dir, 'scaler_v6.pkl')
        anomaly_model_path = os.path.join(base_dir, 'anomaly_model_v6.pkl')
        return load_fraud_model_v4(
            onnx_path=model_path,
            metadata_path=metadata_path,
            anomaly_scaler_path=anomaly_scaler_path,
            anomaly_model_path=anomaly_model_path
        )
    else:
        return load_fraud_model_legacy(model_path)

#асинхронная обертка для загрузки моделей без блокировки event loop
async def load_fraud_model_async(model_path: str, use_v4: bool = True) -> Dict[str, Any]:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, load_fraud_model, model_path, use_v4)

#синхронные функции инференса: предсказание из payload и по return_id
def predict_fraud_from_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    global _fraud_service
    if _fraud_service is None:
        return {'success': False, 'error': 'Fraud v4 model not loaded'}
    try:
        result = _fraud_service.predict_from_web_payload(payload)
        return {'success': True, **result}
    except Exception as e:
        _log(f"[ERROR] Fraud v4 predict from payload: {str(e)}")
        return {'success': False, 'error': str(e)}

def predict_fraud_v4(return_id: int) -> Dict[str, Any]:
    global _fraud_service
    if _fraud_service is None:
        return {'success': False, 'error': 'Fraud v4 model not loaded'}
    try:
        result = _fraud_service.predict_for_return(return_id)
        return {'success': True, **result}
    except Exception as e:
        _log(f"[ERROR] Fraud v4 predict: {str(e)}")
        return {'success': False, 'error': str(e)}

#основная функция предсказания с фоллбэком на легаси модель если v4 недоступен
def predict_fraud(features: FraudFeatures) -> FraudPredictionResponse:
    global _fraud_session, _fraud_input_name, _fraud_service
    #попытка использовать v4 сервис
    if _fraud_service is not None:
        try:
            #конвертация features в payload формат
            payload = {
                "client_id": 0, "order_id": 0,
                "account_age_days": features.account_age_days,
                "total_orders": features.total_purchases,
                "total_returns": features.total_returns,
                "global_return_rate": features.customer_return_rate,
                "avg_order_amount": features.avg_order_amount,
                "order_amount": features.order_amount,
                "items_count": features.items_in_order,
                "discount_amount": features.order_amount * features.discount_percent / 100.0,
                "payment_method": "card",
                "orders_last_30d": features.orders_last_30d,
                "product_category": features.category,
                "is_electronics": bool(features.is_electronics),
                "shipping_region": "Moscow",
                "region_risk_score": features.shipping_region_risk,
                "delivery_city": "Moscow",
                "distance_from_registration_km": features.distance_from_registration_city,
                "card_country_mismatch": bool(features.card_bin_country_mismatch),
                "delivery_address_type": "home",
                "address_match_score": float(features.address_match),
                "is_address_match": bool(features.address_match),
                "returns_last_30d": features.refund_velocity_30d,
                "return_rate_last_30d": features.return_rate_30d,
                "days_since_last_return": features.days_since_last_return,
                "days_since_purchase": features.days_since_purchase,
                "return_channel": features.return_channel,
                "has_receipt": bool(features.has_receipt),
                "tags_removed": bool(features.tags_removed),
                "missing_components": bool(features.missing_components),
                "claimed_reason": features.claimed_reason,
                "ip_velocity_24h": features.ip_velocity_24h,
                "ip_velocity_7d": features.ip_velocity_7d,
                "accounts_per_ip": features.accounts_per_ip,
                "accounts_per_phone": features.accounts_per_phone,
                "accounts_per_device": features.accounts_per_device,
                "device_is_emulator": features.device_is_emulator,
                "device_trust_score": features.device_trust_score,
                "ip_trust_score": features.ip_trust_score,
                "device_new": features.device_new,
                "promo_code_used": features.promo_code_used,
                "weekend_purchase": features.weekend_purchase,
                "refund_velocity_7d": features.refund_velocity_7d,
                "support_ticket_count_30d": features.support_ticket_count_30d,
                "review_count_30d": features.review_count_30d,
                "negative_review_cluster": features.negative_review_cluster,
                "chargeback_history_90d": features.chargeback_history_90d,
                "threat_language_detected": features.threat_language_detected,
                "legal_claim_threat": features.legal_claim_threat,
            }
            result = _fraud_service.predict_from_web_payload(payload)
            if result.get('success'):
                final_score = result.get('combined_score', result.get('probability_fraud', 0.0))
                risk_level = "HIGH" if final_score >= 0.7 else ("MEDIUM" if final_score >= 0.4 else "LOW")
                recommendation = "Отклонить возврат. Высокий риск мошенничества." if final_score >= 0.7 else \
                                ("Требуется дополнительная проверка." if final_score >= 0.4 else "Одобрить возврат. Низкий риск.")
                return FraudPredictionResponse(
                    success=True,
                    score=final_score,
                    risk_level=risk_level,
                    recommendation=recommendation
                )
            else:
                return FraudPredictionResponse(success=False, score=None, error=result.get('error'))
        except Exception as e:
            _log(f"[ERROR] Fraud v4 predict from features: {str(e)}")
            return FraudPredictionResponse(success=False, score=None, error=str(e))
    #фоллбэк на легаси модель
    if _fraud_session is None and _fraud_service is None:
        return FraudPredictionResponse(success=False, score=None, error='Model not loaded')
    if _fraud_session is not None:
        try:
            #подготовка списка признаков для onnx
            feature_list = [
                float(features.account_age_days),
                float(features.total_purchases),
                float(features.total_returns),
                float(features.customer_return_rate),
                float(features.avg_order_amount),
                float(features.order_amount),
                float(features.items_in_order),
                float(features.discount_percent),
                float(features.payment_method_risk),
                float(features.amount_deviation),
                float(features.orders_last_30d),
                float(features.return_rate_30d),
                float(features.refund_velocity_30d),
                float(features.days_since_last_return),
                float(features.days_since_purchase),
                float(features.has_receipt),
                float(features.receipt_provided),
                float(features.tags_removed),
                float(features.missing_components),
                float(features.order_hour),
                float(features.high_value_flag),
                float(features.order_time_night),
                float(features.fast_return_flag),
                float(features.new_account_flag),
                float(features.first_order_discount_abuse),
                float(features.is_electronics),
                float(features.ip_velocity_24h),
                float(features.ip_velocity_7d),
                float(features.accounts_per_ip),
                float(features.accounts_per_phone),
                float(features.accounts_per_device),
                float(features.device_is_emulator),
                float(features.device_trust_score),
                float(features.ip_trust_score),
                float(features.address_match),
                float(features.device_new),
                float(features.promo_code_used),
                float(features.weekend_purchase),
                float(features.refund_velocity_7d),
                float(features.support_ticket_count_30d),
                float(features.review_count_30d),
                float(features.negative_review_cluster),
                float(features.shipping_region_risk),
                float(features.distance_from_registration_city),
                float(features.card_bin_country_mismatch),
                float(features.chargeback_history_90d),
                float(features.threat_language_detected),
                float(features.legal_claim_threat),
            ]
            input_data = np.array(feature_list, dtype=np.float32).reshape(1, -1)
            outputs = _fraud_session.run(None, {_fraud_input_name: input_data})
            #извлечение скоринга из выходов модели
            score = None
            if len(outputs) >= 2:
                prob_map = outputs[1][0]
                if isinstance(prob_map, dict):
                    score = float(prob_map.get(1, prob_map.get('1', list(prob_map.values())[1])))
                else:
                    score = float(prob_map[1]) if len(prob_map) > 1 else float(prob_map[0])
            elif len(outputs) >= 1:
                score = float(outputs[0][0][1]) if outputs[0].shape[-1] >= 2 else float(outputs[0][0][0])
            final_score = max(0.0, min(1.0, score)) if score is not None else 0.0
            #определение уровня риска и рекомендации
            if final_score >= 0.7:
                risk_level = "HIGH"
                recommendation = "Отклонить возврат. Высокий риск мошенничества."
            elif final_score >= 0.4:
                risk_level = "MEDIUM"
                recommendation = "Требуется дополнительная проверка."
            else:
                risk_level = "LOW"
                recommendation = "Одобрить возврат. Низкий риск."
            return FraudPredictionResponse(
                success=True,
                score=final_score,
                risk_level=risk_level,
                recommendation=recommendation
            )
        except Exception as e:
            _log(f"[ERROR] Fraud legacy predict: {str(e)}")
            return FraudPredictionResponse(success=False, score=None, error=str(e))
    return FraudPredictionResponse(
        success=False,
        score=None,
        error='No model available'
    )

#асинхронная обертка для выполнения инференса в фоновом потоке
async def predict_fraud_async(features: FraudFeatures) -> FraudPredictionResponse:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, predict_fraud, features)

#вспомогательные функции для чата: предобработка текста и инициализация моделей
def _preprocess_text(text: str) -> List[str]:
    return re.findall(r'[\wа-яё]+', text.lower())

def _init_chat_model(model_path: str, tokenizer_dir: Optional[str] = None) -> bool:
    global _chat_session, _chat_tokenizer, _chat_input_names
    try:
        tok_dir = tokenizer_dir or os.path.dirname(model_path)
        tok_path = os.path.join(tok_dir, 'tokenizer.json')
        if not os.path.exists(tok_path):
            if os.path.exists('models/tokenizer.json'):
                tok_path = 'models/tokenizer.json'
            else:
                raise FileNotFoundError(f"Tokenizer not found at: {tok_path} or current dir")
        _chat_tokenizer = Tokenizer.from_file(tok_path)
        pad_id = _chat_tokenizer.token_to_id('[PAD]') or 0
        _chat_tokenizer.enable_padding(pad_id=pad_id)
        _chat_tokenizer.enable_truncation(max_length=128)
        _chat_session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        _chat_input_names = [i.name for i in _chat_session.get_inputs()]
        #если RAG-сервис уже создан — подключаем к нему эмбеддинги
        if _rag_service is not None:
            _rag_service.set_embedding_fn(_get_embedding)
        _log(f"[CHAT] Model ready. Inputs: {_chat_input_names}")
        return True
    except Exception as e:
        _log(f"[ERROR] Chat init: {e}")
        return False

#получение векторных эмбеддингов текста через усреднение последнего скрытого слоя
def _get_embedding(text: str) -> np.ndarray:
    global _chat_tokenizer, _chat_session, _chat_input_names
    if _chat_tokenizer is None or _chat_session is None:
        raise RuntimeError("Chat models not initialized")
    encoded = _chat_tokenizer.encode(text)
    input_ids = np.array([encoded.ids], dtype=np.int64)
    attention_mask = np.array([encoded.attention_mask], dtype=np.int64)
    model_inputs = {
        _chat_input_names[0]: input_ids,
        'attention_mask': attention_mask,
    }
    if 'token_type_ids' in _chat_input_names:
        token_type_ids = np.zeros_like(input_ids, dtype=np.int64)
        model_inputs['token_type_ids'] = token_type_ids
    outputs = _chat_session.run(None, model_inputs)
    last_hidden = outputs[0][0]
    mask = np.array(encoded.attention_mask)[:, None].astype(np.float32)
    sum_embeddings = np.sum(last_hidden * mask, axis=0)
    count_embeddings = np.sum(mask) + 1e-9
    pooled = sum_embeddings / count_embeddings
    norm = np.linalg.norm(pooled)
    if norm > 0:
        pooled = pooled / norm
    return pooled

#загрузка qa базы, построение bm25 индекса и вычисление эмбеддингов ответов
def _load_qa_data(qa_path: str) -> bool:
    global _qa_data, _qa_embeddings, _bm25_index, _qa_question_tokens, _qa_answer_tokens
    try:
        with open(qa_path, 'r', encoding='utf-8-sig') as f:
            _qa_data = json.load(f)
        if not _qa_data:
            raise ValueError("QA file is empty")
        questions = [item.get('question', '') for item in _qa_data]
        answers = [item.get('answer', '') for item in _qa_data]
        _log("[QA] Computing embeddings...")
        if _chat_session is not None:
            try:
                _qa_embeddings = np.array([_get_embedding(a) for a in answers])
            except Exception as e:
                _log(f"[WARN] Embedding computation failed: {e}. Falling back to BM25 only.")
                _qa_embeddings = None
        else:
            _qa_embeddings = None
        def tokenize(t: str) -> List[str]:
            return _preprocess_text(t)
        _qa_question_tokens = [tokenize(q) for q in questions]
        _qa_answer_tokens = [tokenize(a) for a in answers]
        combined_corpus = [q + a for q, a in zip(_qa_question_tokens, _qa_answer_tokens)]
        _bm25_index = BM25Okapi(combined_corpus)
        _log(f"[QA] Loaded {len(_qa_data)} Q&A pairs (BM25 index built on Q+A)")
        return True
    except Exception as e:
        _log(f"[ERROR] QA load: {e}")
        return False

#дефолтные ответы для чата при отсутствии данных или неудачном поиске
def _chat_fallback(message: str) -> str:
    msg_lower = message.lower().strip()
    if any(w in msg_lower for w in ['привет', 'здравствуй']):
        return "Привет! Я AI-помощник FraudReturn Shield. Чем могу помочь?"
    elif any(w in msg_lower for w in ['риск', 'мошенничество', '100%']):
        return "⚠️ Высокий риск: новый аккаунт, нет чека, быстрый возврат, сумма >30к ₽."
    elif any(w in msg_lower for w in ['штраф', 'накладная', 'приемка', 'возврат']):
        return "Я могу найти ответ в базе знаний. Попробуйте спросить конкретнее, например: 'Как формируется накладная?'"
    return "Я специализируюсь на оценке риска возвратов и документации. Спросите о факторах риска или процедурах."

#гибридный поиск с комбинированием косинусной схожести и bm25 весов
def _hybrid_search(query: str, top_k: int = 5) -> str:
    global _qa_data, _qa_embeddings, _bm25_index, _qa_question_tokens
    if not _qa_data:
        return _chat_fallback(query)
    query_tokens = _preprocess_text(query)
    if not query_tokens:
        return "Пожалуйста, задайте вопрос словами."
    semantic_scores = np.zeros(len(_qa_data))
    use_semantic = False
    if _chat_session is not None and _qa_embeddings is not None:
        try:
            query_emb = _get_embedding(query)
            semantic_scores = np.dot(_qa_embeddings, query_emb)
            use_semantic = True
        except Exception as e:
            _log(f"[SEARCH] Semantic search error: {e}")
    bm25_scores = _bm25_index.get_scores(query_tokens)
    final_scores = np.zeros(len(_qa_data))
    if use_semantic:
        max_bm25 = np.max(bm25_scores) if np.max(bm25_scores) > 0 else 1.0
        norm_bm25 = bm25_scores / (max_bm25 + 1e-6)
        final_scores = 0.6 * semantic_scores + 0.4 * norm_bm25
    else:
        final_scores = bm25_scores
    top_indices = final_scores.argsort()[-top_k:][::-1]
    _log(f"[SEARCH] 🔍 Query: '{query}'")
    for i, idx in enumerate(top_indices):
        q_text = _qa_data[idx].get('question', '')[:60]
        s_score = semantic_scores[idx] if use_semantic else 0.0
        b_score = bm25_scores[idx]
        _log(f"[SEARCH] Top-{i+1}: sem={s_score:.3f}, bm25={b_score:.3f} | Q: {q_text}...")
    SEMANTIC_THRESHOLD = 0.65
    BM25_THRESHOLD = 5.0
    best_candidate = None
    best_score = -1.0
    for idx in top_indices:
        score = final_scores[idx]
        sem_val = semantic_scores[idx] if use_semantic else 0.0
        bm25_val = bm25_scores[idx]
        candidate_quality = 0.0
        if sem_val >= SEMANTIC_THRESHOLD:
            candidate_quality = sem_val + 0.1
        elif bm25_val >= BM25_THRESHOLD:
            candidate_quality = 0.5 + (bm25_val / 20.0)
        elif sem_val >= 0.4 and bm25_val >= 2.0:
            candidate_quality = sem_val * 0.7 + (bm25_val / 20.0) * 0.3
        if candidate_quality > best_score:
            best_score = candidate_quality
            best_candidate = _qa_data[idx].get('answer', '')
    if best_candidate and best_score > 0.4:
        return best_candidate
    if len(top_indices) > 0 and bm25_scores[top_indices[0]] >= 3.0:
        idx = top_indices[0]
        _log(f"[SEARCH] ⚠️ Using weak BM25 match")
        return _qa_data[idx].get('answer', '')
    _log(f"[SEARCH] ❌ No good match found (best_score={best_score:.3f})")
    return "🤷‍♂️ Не нашёл точного ответа. Попробуйте переформулировать вопрос, используя ключевые слова из документации (например: 'штраф', 'накладная', 'акт')."

#основные функции обработки запросов чата и асинхронная обертка
def chat_query(message: str, qa_path: Optional[str] = None, model_path: Optional[str] = None) -> str:
    global _chat_session, _qa_data
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if model_path and _chat_session is None:
        _init_chat_model(model_path)
    if _qa_data is None:
        if qa_path is None:
            qa_path = os.path.join(script_dir, 'qa.json')
            if not os.path.exists(qa_path):
                qa_path = 'other/qa.json'
        if os.path.exists(qa_path):
            _load_qa_data(qa_path)
    if _qa_data is None:
        return _chat_fallback(message)
    try:
        response = _hybrid_search(message)
        return response
    except Exception as e:
        _log(f"[ERROR] Search failed: {e}")
        import traceback
        traceback.print_exc(file=sys.stderr)
        return _chat_fallback(message)

async def chat_query_async(message: str, qa_path: Optional[str] = None, model_path: Optional[str] = None) -> str:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, chat_query, message, qa_path, model_path)


#RAG-вариант ассистента: гибридный retrieval (BM25 + эмбеддинги BERT) + генерация по контексту
def _get_rag_service() -> RagService:
    global _rag_service
    if _rag_service is None:
        with _rag_lock:
            if _rag_service is None:
                script_dir = os.path.dirname(os.path.abspath(__file__))
                qa_path = os.path.join(script_dir, 'other', 'qa.json')
                if not os.path.exists(qa_path):
                    qa_path = 'other/qa.json'
                docs_dir = os.path.join(script_dir, 'other', 'rag_docs')
                if not os.path.isdir(docs_dir):
                    docs_dir = 'other/rag_docs'
                emb_fn = _get_embedding if _chat_session is not None else None
                _rag_service = RagService(qa_path=qa_path, docs_dir=docs_dir, embedding_fn=emb_fn)
                _log(f"[RAG] corpus ready: {len(_rag_service.docs)} docs, sources={_rag_service.source_counts}, "
                     f"llm={'on' if _rag_service.llm_fn is not None else 'off'}")
    return _rag_service


def rag_query(message: str) -> Dict[str, Any]:
    try:
        svc = _get_rag_service()
        if _chat_session is not None and svc.embedding_fn is None:
            svc.set_embedding_fn(_get_embedding)
        return svc.answer(message)
    except Exception as e:
        _log(f"[ERROR] RAG query failed: {e}")
        return {'answer': _chat_fallback(message), 'sources': [], 'mode': 'fallback',
                'retrieved': 0, 'llm_used': False}


async def rag_query_async(message: str) -> Dict[str, Any]:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, rag_query, message)

#управление жизненным циклом fastapi и автозагрузка моделей при старте
@asynccontextmanager
async def lifespan(app: FastAPI):
    _log("[INFO] Starting FraudReturn Shield API...")
    onnx_path = "models/v6/fraud_model_v6.onnx"
    metadata_path = "models/v6/metadata_v6.json"
    anomaly_scaler_path = "models/v6/scaler_v6.pkl"
    anomaly_model_path = "models/v6/anomaly_model_v6.pkl"
    if os.path.exists(onnx_path) and os.path.exists(metadata_path) and \
       os.path.exists(anomaly_scaler_path) and os.path.exists(anomaly_model_path):
        _log(f"[INFO] Auto-loading Fraud v4 model: {onnx_path}")
        result = load_fraud_model_v4(
            onnx_path=onnx_path,
            metadata_path=metadata_path,
            anomaly_scaler_path=anomaly_scaler_path,
            anomaly_model_path=anomaly_model_path,
            db_connection_string=None
        )
        if result['success']:
            _log("[INFO] ✅ Fraud v4 model loaded successfully at startup")
        else:
            _log(f"[WARNING] ⚠️  Fraud v4 model load failed at startup: {result.get('error')}")
    else:
        _log("[WARNING] ⚠️  Model files not found, skipping auto-load")
    #автозагрузка BERT для эмбеддингов чата/RAG (семантический поиск работает сразу)
    chat_model_path = "models/Bert.onnx"
    if os.path.exists(chat_model_path):
        if _init_chat_model(chat_model_path):
            _log("[INFO] ✅ Chat/embedding model loaded at startup (Bert.onnx)")
        else:
            _log("[WARNING] Chat model not loaded, RAG/hybrid will use BM25 only")

    #фоновый прогрев эмбеддингов (RAG-корпус + QA-база), чтобы первый запрос не ждал расчёта
    if _chat_session is not None:
        def _warmup_nlp():
            try:
                svc = _get_rag_service()
                svc._ensure_embeddings()
                _log(f"[RAG] embeddings warmup done ({len(svc.docs)} docs)")
                if _qa_data is None and _chat_session is not None:
                    script_dir = os.path.dirname(os.path.abspath(__file__))
                    qa_path = os.path.join(script_dir, 'qa.json')
                    if not os.path.exists(qa_path):
                        qa_path = 'other/qa.json'
                    if os.path.exists(qa_path):
                        _load_qa_data(qa_path)
            except Exception as e:
                _log(f"[WARN] NLP warmup failed: {e}")
        threading.Thread(target=_warmup_nlp, daemon=True, name='nlp-warmup').start()
    yield
    _log("[INFO] Shutting down FraudReturn Shield API...")

#инициализация fastapi приложения и привязка lifespan менеджера
app = FastAPI(
    title="FraudReturn Shield API",
    description="API для оценки риска мошеннических возвратов и чат-помощник",
    version="1.0.0",
    lifespan=lifespan
)

#настройка cors middleware: только доверенные источники (веб-интерфейс Go)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#middleware internal-токена: ML API доступен только бэкенду Go (или с токеном)
@app.middleware("http")
async def internal_token_middleware(request, call_next):
    if request.url.path.startswith("/api/"):
        if INTERNAL_API_TOKEN:
            if request.headers.get("X-Internal-Token") != INTERNAL_API_TOKEN:
                from fastapi.responses import JSONResponse
                return JSONResponse(status_code=401, content={"success": False, "error": "Unauthorized"})
        else:
            _log("[WARN] INTERNAL_API_TOKEN не задан — ML API доступен без авторизации (только для dev)")
    return await call_next(request)

#api эндпоинты для предсказаний и работы с базой данных
@app.post("/api/predict-fraud-payload", response_model=FraudV4PredictionResponse)
async def api_predict_fraud_payload(request: FraudPayloadRequest):
    global _fraud_service
    if _fraud_service is None:
        return FraudV4PredictionResponse(
            success=False,
            error='Fraud v4 model not loaded. Call /api/load-models first with fraud_model_v4_27patterns.onnx'
        )
    try:
        payload = request.model_dump()
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(_executor, predict_fraud_from_payload, payload)
        if result.get('success'):
            return FraudV4PredictionResponse(
                success=True,
                return_id=result.get('return_id'),
                client_id=result.get('client_id'),
                order_id=result.get('order_id'),
                probability_fraud=result.get('probability_fraud'),
                anomaly_score=result.get('anomaly_score'),
                is_anomaly=result.get('is_anomaly'),
                combined_score=result.get('combined_score'),
                decision=result.get('decision'),
                top_features=result.get('top_features', []),
                model_version=result.get('model_version'),
                timestamp=result.get('timestamp')
            )
        else:
            return FraudV4PredictionResponse(success=False, error=result.get('error'))
    except Exception as e:
        _log(f"[ERROR] API predict fraud payload: {str(e)}")
        return FraudV4PredictionResponse(success=False, error=str(e))

#эндпоинты получения клиента, заказов и деталей заказа из postgres
@app.get("/api/client/{client_id}")
async def get_client(client_id: int):
    conn = None
    try:
        conn = psycopg2.connect(**DB_PARAMS)
        cur = conn.cursor(cursor_factory=RealDictCursor)
        cur.execute("""
            SELECT client_id, account_age_days, total_orders, total_returns,
                   avg_order_amount, created_at
            FROM clients
            WHERE client_id = %s
        """, (client_id,))
        client = cur.fetchone()
        cur.close()
        if client:
            return {
                "client_id": client['client_id'],
                "account_age_days": client['account_age_days'],
                "total_orders": client['total_orders'],
                "total_returns": client['total_returns'],
                "avg_order_amount": float(client['avg_order_amount']) if client['avg_order_amount'] else 0
            }
        raise HTTPException(status_code=404, detail="Клиент не найден")
    except HTTPException:
        raise
    except Exception as e:
        _log(f"[ERROR] Get client: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if conn:
            conn.close()

@app.get("/api/orders")
async def get_orders(client_id: int = None, q: str = ""):
    conn = None
    try:
        conn = psycopg2.connect(**DB_PARAMS)
        cur = conn.cursor(cursor_factory=RealDictCursor)
        if client_id:
            cur.execute("""
                SELECT order_id, client_id, order_amount, items_count,
                       product_category, order_timestamp
                FROM orders
                WHERE client_id = %s
                ORDER BY order_timestamp DESC
                LIMIT 50
            """, (client_id,))
        else:
            if q and q.isdigit():
                cur.execute("""
                    SELECT order_id, client_id, order_amount, items_count,
                           product_category, order_timestamp
                    FROM orders
                    WHERE order_id::text LIKE %s
                    ORDER BY order_timestamp DESC
                    LIMIT 50
                """, (f"%{q}%",))
            else:
                cur.execute("""
                    SELECT order_id, client_id, order_amount, items_count,
                           product_category, order_timestamp
                    FROM orders
                    ORDER BY order_timestamp DESC
                    LIMIT 50
                """)
        orders = cur.fetchall()
        cur.close()
        return {
            "orders": [
                {
                    "order_id": o['order_id'],
                    "client_id": o['client_id'],
                    "order_amount": float(o['order_amount']) if o['order_amount'] else 0,
                    "items_count": o['items_count'],
                    "product_category": o['product_category'],
                    "order_timestamp": o['order_timestamp'].isoformat() if o['order_timestamp'] else None
                }
                for o in orders
            ]
        }
    except Exception as e:
        _log(f"[ERROR] Get orders: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if conn:
            conn.close()

@app.get("/api/order/{order_id}")
async def get_order(order_id: int):
    conn = None
    try:
        conn = psycopg2.connect(**DB_PARAMS)
        cur = conn.cursor(cursor_factory=RealDictCursor)
        cur.execute("""
            SELECT order_id, client_id, order_amount, items_count,
                   discount_amount, payment_method, order_timestamp,
                   product_category, is_electronics
            FROM orders
            WHERE order_id = %s
        """, (order_id,))
        order = cur.fetchone()
        cur.close()
        if order:
            return {
                "order_id": order['order_id'],
                "client_id": order['client_id'],
                "order_amount": float(order['order_amount']) if order['order_amount'] else 0,
                "items_count": order['items_count'],
                "discount_amount": float(order['discount_amount']) if order['discount_amount'] else 0,
                "payment_method": order['payment_method'],
                "product_category": order['product_category'],
                "is_electronics": order['is_electronics']
            }
        raise HTTPException(status_code=404, detail="Заказ не найден")
    except HTTPException:
        raise
    except Exception as e:
        _log(f"[ERROR] Get order: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if conn:
            conn.close()

#системные эндпоинты: корень, health check, загрузка моделей
@app.get("/")
async def root():
    return {
        "service": "FraudReturn Shield API",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "load_model": "/api/load-models",
            "predict_fraud": "/api/predict-fraud",
            "chat": "/api/chat",
            "chat_rag": "/api/chat/rag",
            "get_client": "/api/client/{client_id}",
            "get_orders": "/api/orders",
            "get_order": "/api/order/{order_id}"
        }
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "fraud_model_loaded": _fraud_service is not None or _fraud_session is not None,
        "fraud_v4_loaded": _fraud_service is not None,
        "chat_model_loaded": _chat_session is not None,
        "qa_data_loaded": _qa_data is not None,
        "rag_ready": _rag_service is not None,
        "rag_documents": len(_rag_service.docs) if _rag_service is not None else 0,
        "rag_llm_enabled": bool(_rag_service is not None and _rag_service.llm_fn is not None),
    }

@app.post("/api/load-models", response_model=LoadModelResponse)
async def api_load_model(request: LoadModelRequest):
    #загрузка только по whitelist имён файлов внутри models/ (защита от pickle-RCE)
    model_name = os.path.basename(request.model_path.replace('\\', '/'))
    if model_name not in ALLOWED_MODEL_FILES:
        return LoadModelResponse(success=False, error=f"Model not allowed: {model_name}. Allowed: {sorted(ALLOWED_MODEL_FILES)}")
    safe_path = os.path.join("models", model_name)
    if request.model_type == "fraud":
        result = load_fraud_model(safe_path, use_v4=request.use_v4)
        return LoadModelResponse(success=result['success'], error=result.get('error'))
    elif request.model_type == "chat":
        success = _init_chat_model(safe_path)
        return LoadModelResponse(success=success, error=None if success else "Failed to initialize chat models")
    else:
        return LoadModelResponse(success=False, error=f"Unknown models type: {request.model_type}")

#эндпоинты предсказания фрода и чата с асинхронной обработкой
@app.post("/api/predict-fraud", response_model=FraudPredictionResponse)
async def api_predict_fraud(features: FraudFeatures):
    return await predict_fraud_async(features)

@app.post("/api/predict-fraud-v4", response_model=FraudV4PredictionResponse)
async def api_predict_fraud_v4(request: FraudV4PredictionRequest):
    global _fraud_service
    if _fraud_service is None:
        return FraudV4PredictionResponse(
            success=False,
            error='Fraud v4 model not loaded. Call /api/load-models first with fraud_model_v4_27patterns.onnx'
        )
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(_executor, predict_fraud_v4, request.return_id)
        if result.get('success'):
            return FraudV4PredictionResponse(
                success=True,
                return_id=result.get('return_id'),
                client_id=result.get('client_id'),
                order_id=result.get('order_id'),
                probability_fraud=result.get('probability_fraud'),
                anomaly_score=result.get('anomaly_score'),
                is_anomaly=result.get('is_anomaly'),
                combined_score=result.get('combined_score'),
                decision=result.get('decision'),
                top_features=result.get('top_features', []),
                model_version=result.get('model_version'),
                timestamp=result.get('timestamp')
            )
        else:
            return FraudV4PredictionResponse(success=False, error=result.get('error'))
    except Exception as e:
        _log(f"[ERROR] API predict fraud v4: {str(e)}")
        return FraudV4PredictionResponse(success=False, error=str(e))

#обработчик чата: mode=hybrid (старый BM25+эмбеддинги) или mode=rag (retrieval + генерация)
async def _rag_chat_response(message: str) -> ChatResponse:
    result = await rag_query_async(message)
    return ChatResponse(response=result.get('answer', ''), mode=result.get('mode'),
                        sources=result.get('sources', []), error=None)

@app.post("/api/chat", response_model=ChatResponse)
async def api_chat(request: ChatRequest):
    if not request.message.strip():
        return ChatResponse(response="Пожалуйста, задайте вопрос.", mode=request.mode)
    if (request.mode or '').strip().lower() == 'rag':
        return await _rag_chat_response(request.message)
    response = await chat_query_async(request.message)
    return ChatResponse(response=response, mode='hybrid')

@app.post("/api/chat/rag", response_model=ChatResponse)
async def api_chat_rag(request: ChatRequest):
    if not request.message.strip():
        return ChatResponse(response="Пожалуйста, задайте вопрос.", mode='rag')
    return await _rag_chat_response(request.message)

#точка входа для запуска uvicorn сервера на всех интерфейсах
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)