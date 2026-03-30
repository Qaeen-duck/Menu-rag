from fastapi import APIRouter, HTTPException
from datetime import datetime


router = APIRouter(prefix="/system", tags=["System"])

"""
系统管理模块
"""
@router.get("/health")
async def health():
    """
    处理健康检查请求
    """
    """健康检查端点"""
    return {
        "status": "healthy",
        "timestamp": str(datetime.now()),
        "service": "RAG System"
    }