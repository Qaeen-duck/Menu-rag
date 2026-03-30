"""
Web服务处理模块
负责处理Web API和静态文件服务
"""

import logging
import json
import time
import os
import concurrent.futures
from datetime import datetime
from typing import Dict, Any, Optional

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)


class WebServiceHandler:
    """
    Web服务处理器

    功能：
    1. API路由处理
    2. 静态文件服务
    3. 错误处理
    4. 响应格式化
    """

    def __init__(self, rag_system):
        self.rag_system = rag_system
        self.app: Optional[FastAPI] = None

    def setup_fastapi_app(self):
        """初始化FastAPI应用"""

        self.app = FastAPI(
            title="RAG System API",
            description="RAG后端服务系统",
            version="1.0"
        )

        # 添加CORS中间件

        # 静态文件

        # 设置路由
        self._setup_routes()

        return self.app

    def _setup_routes(self):
        """设置路由"""
        app = self.app

        @app.get("/health")
        def health_check():
            """健康检查端点"""
            return {
                "status": "healthy",
                "timestamp": str(datetime.now()),
                "service": "RAG System"
            }

        @app.post("/api/chat")
        def chat(data: Dict[str, Any]):
            """处理聊天请求"""
            return self._handle_chat_request(data)

        @app.post("/api/chat/stream")
        def chat_steam(data: Dict[str, Any]):
            return self._handle_stream_request(data)
        
        @app.get("/app/stats")
        def get_stats():
            return self._handle_stats_request()

        # ==========================
        # Chat API
        # ==========================

    def _handle_chat_request(self, data):
        """处理聊天请求"""
        try:
            query = data.get("message", "")
            session_id = data.get("session_id", "")

            if not query:
                raise HTTPException(status_code=400, detail="消息不能为空")

            cached_response = None
            enhanced_query = query  # 获得增强的查询上下文

            def check_cache():
                """检查缓存"""
                nonlocal cached_response
                cached_response = self.rag_system.cache_manager.check_semantic_cache(query, session_id)

            def prepare_query():
                """准备查询"""
                nonlocal enhanced_query
                enhanced_query = self.rag_system.cache_manager.get_context_for_query(session_id, query)

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                future_cache = executor.submit(check_cache)
                future_query = executor.submit(prepare_query)

                concurrent.futures.wait([future_cache], timeout=1)

                if cached_response:     # 检测到相似问题的缓存
                    future_query.cancel()

                    self.rag_system.cache_manager.add_to_context(session_id, query, cached_response)

                    return {
                        "response": cached_response,
                        "query": query,
                        "session_id": session_id,
                        "timestamp": str(datetime.now()),
                        "from_cache": True,
                    }

                concurrent.futures.wait([future_query], timeout=2)

            documents, analysis = self.rag_system.query_router.route_query(
                query=enhanced_query,
                top_k=self.rag_system.config.top_k
            )
            response = self.rag_system.generation_module.generate_adaptive_answer(
                enhanced_query,
                documents
            )
            self.rag_system.cache_manager.add_to_semantic_cache(
                query, response, session_id
            )
            self.rag_system.cache_manager.add_to_context(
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

    def _handle_stream_request(self, data):
        """处理流式聊天请求"""
        query = data.get("message", "")
        session_id = data.get("session_id", "")

        if not query:
            raise HTTPException(status_code=400, detail="消息不能为空")

        def generate():
            try:
                cached_response = None
                enhanced_query = query

                def check_cache():
                    """检查缓存"""
                    nonlocal cached_response
                    cached_response = self.rag_system.cache_manager.check_semantic_cache(query, session_id)

                def prepare_query():
                    """准备查询"""
                    nonlocal enhanced_query
                    enhanced_query = self.rag_system.cache_manager.get_context_for_query(session_id, query)

                # 并行执行缓存检查和查询预处理
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                    future_cache = executor.submit(check_cache)
                    future_query = executor.submit(prepare_query)

                    concurrent.futures.wait([future_cache], timeout=1)

                    if cached_response:
                        # 缓存命中，快速返回
                        future_query.cancel()

                        self.rag_system.cache_manager.add_to_context(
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
                documents, analysis = self.rag_system.query_router.route_query(
                    query=enhanced_query,
                    top_k=self.rag_system.config.top_k
                )

                # 流式生成答案
                full_response = ""
                for chunk in self.rag_system.generation_module.generate_adaptive_answer_stream(enhanced_query,
                                                                                               documents):
                    full_response += chunk
                    data_obj = {"chunk": chunk}
                    yield f"data: {json.dumps(data_obj)}\n\n"

                # 将完整结果添加到会话缓存和上下文
                self.rag_system.cache_manager.add_to_semantic_cache(query, full_response, session_id)
                self.rag_system.cache_manager.add_to_context(session_id, query, full_response)

                # 发送结束标记
                yield f"data: [DONE]\n\n"

            except Exception as e:
                logger.error(f"Stream API错误: {e}")
                error_msg = f"抱歉，处理您的问题时出现错误：{str(e)}"
                data_obj = {"chunk": error_msg}
                yield f"data: {json.dumps(data_obj)}\n\n"
                yield f"data: [DONE]\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    def _handle_stats_request(self):
        """处理统计信息请求"""
        try:
            stats = {
                "cache_stats": self.rag_system.cache_manager.get_session_stats(),
                "route_stats": self.rag_system.query_router.get_route_statistics(),
                "system_info": {
                    "timestamp": str(datetime.now()),
                    "status": "running"
                }
            }
            return stats
        except Exception as e:
            logger.error(f"统计 API错误: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    







