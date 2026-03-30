from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from services.rag_service import rag_service
from schemas.query_schema import QueryRequest

import logging
from datetime import datetime
import concurrent.futures
from typing import Dict, Any, Optional
import time
import json

logger = logging.getLogger(__name__)


router = APIRouter(prefix="/rag", tags=["RAG"])


@router.post("/chat")
async def chat(data: QueryRequest):
    """
    处理普通聊天请求
    """
    try:
        query = data.message
        session_id = data.session_id

        if not query:
            raise HTTPException(status_code=400, detail="消息不能为空")

        cached_response = None
        enhanced_query = query  # 获得增强的查询上下文

        def check_cache():
            """检查缓存"""
            nonlocal cached_response
            cached_response = rag_service.cache_manager.check_semantic_cache(query, session_id)

        def prepare_query():
            """准备查询"""
            nonlocal enhanced_query
            enhanced_query = rag_service.cache_manager.get_context_for_query(session_id, query)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            future_cache = executor.submit(check_cache)
            future_query = executor.submit(prepare_query)

            concurrent.futures.wait([future_cache], timeout=1)

            if cached_response:  # 检测到相似问题的缓存
                future_query.cancel()

                rag_service.cache_manager.add_to_context(session_id, query, cached_response)

                return {
                    "response": cached_response,
                    "query": query,
                    "session_id": session_id,
                    "timestamp": str(datetime.now()),
                    "from_cache": True,
                }

            concurrent.futures.wait([future_query], timeout=2)

        # print(rag_service.query_router)
        documents, analysis = rag_service.query_router.route_query(
            query=enhanced_query,
            top_k=rag_service.config.top_k
        )
        response = rag_service.generation_module.generate_adaptive_answer(
            enhanced_query,
            documents
        )
        rag_service.cache_manager.add_to_semantic_cache(
            query, response, session_id
        )
        rag_service.cache_manager.add_to_context(
            session_id, query, response
        )
        return {
            "response": response,
            "query": query,
            "session_id": session_id,
            "timestamp": str(datetime.now()),
            "from_cache": False,
        }
    except Exception as e:
        logger.error(f"Chat API Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
async def chat_stream(data: QueryRequest):
    """
    处理流式聊天请求
    """
    query = data.message
    session_id = data.session_id

    if not query:
        raise HTTPException(status_code=400, detail="消息不能为空")

    def generate():
        try:
            cached_response = None
            enhanced_query = query

            def check_cache():
                """检查缓存"""
                nonlocal cached_response
                cached_response = rag_service.cache_manager.check_semantic_cache(query, session_id)

            def prepare_query():
                """准备查询"""
                nonlocal enhanced_query
                enhanced_query = rag_service.cache_manager.get_context_for_query(session_id, query)

            # 并行执行缓存检查和查询预处理
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                future_cache = executor.submit(check_cache)
                future_query = executor.submit(prepare_query)

                concurrent.futures.wait([future_cache], timeout=1)

                if cached_response:
                    # 缓存命中，快速返回
                    future_query.cancel()

                    rag_service.cache_manager.add_to_context(
                        session_id, query, cached_response
                    )
                    chunk_size = 3
                    for i in range(0, len(cached_response), chunk_size):
                        chunk = cached_response[i:i + chunk_size]
                        data_obj = {"chunk": chunk, "from_cache": True}
                        yield f"data: {json.dumps(data_obj)}\n\n"
                        time.sleep(0.02)  # 更快的流式响应
                    yield f"data: [DONE]\n\n"
                    return

                # 缓存未命中，等待查询预处理完成
                concurrent.futures.wait([future_query], timeout=2)

            # 缓存未命中，执行完整的RAG流程
            documents, analysis = rag_service.query_router.route_query(
                query=enhanced_query,
                top_k=rag_service.config.top_k
            )

            # 流式生成答案
            full_response = ""
            for chunk in rag_service.generation_module.generate_adaptive_answer_stream(enhanced_query,
                                                                                           documents):
                full_response += chunk
                data_obj = {"chunk": chunk}
                yield f"data: {json.dumps(data_obj)}\n\n"

            # 将完整结果添加到会话缓存和上下文
            rag_service.cache_manager.add_to_semantic_cache(query, full_response, session_id)
            rag_service.cache_manager.add_to_context(session_id, query, full_response)

            # 发送结束标记
            yield f"data: [DONE]\n\n"

        except Exception as e:
            logger.error(f"Stream API错误: {e}")
            error_msg = f"抱歉，处理您的问题时出现错误：{str(e)}"
            data_obj = {"chunk": error_msg}
            yield f"data: {json.dumps(data_obj)}\n\n"
            yield f"data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/chat/stats")
async def get_stats():
    """处理统计信息请求"""
    try:
        stats = {
            "cache_stats": rag_service.cache_manager.get_session_stats(),
            "route_stats": rag_service.query_router.get_route_statistics(),
            "system_info": {
                "timestamp": str(datetime.now()),
                "status": "running"
            }
        }
        return stats
    except Exception as e:
        logger.error(f"统计 API错误: {e}")
        raise HTTPException(status_code=500, detail=str(e))