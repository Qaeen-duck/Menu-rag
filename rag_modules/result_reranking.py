"""
结果重排模块
基于查询-文档相关性的精细重排
使用轻量级重排模型（Cross-Encoder）
"""

import logging
from typing import List, Dict
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

class ResultReranker:
    """
    结果重排器
    使用Cross-Encoder进行精细重排
    """
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        logger.info(f"初始化结果重排器: {model_name}")
        self.model = CrossEncoder(model_name)
        logger.info(f"模型加载完成: {model_name}")

    def rerank_documents(self, query: str, documents: List[Document], top_k: int = 5, 
                       use_original_score: bool = True, original_weight: float = 0.3) -> List[Document]:
        """
        对查询结果进行重排
        
        Args:
            query: 查询文本
            documents: 待重排的文档列表
            top_k: 返回前k个文档
            use_original_score: 是否融合原始检索分数
            original_weight: 原始分数的权重（0.0-1.0）
        """
        if len(documents) == 0:
            return documents

        # 获取文档内容，清理可能的噪音
        doc_texts = []
        for doc in documents:
            content = doc.page_content
            # 清理过多的换行和空格
            content = ' '.join(content.split())
            # 限制长度，避免过长影响模型判断
            if len(content) > 512:
                content = content[:512]
            doc_texts.append(content)
        
        # 使用 rank 方法进行重排（比 predict 更准确）
        logger.info(f"对{len(doc_texts)}个文档进行重排...")
        rerank_results = self.model.rank(query, doc_texts, top_k=None)
        
        # 提取重排分数
        rerank_scores = [result['score'] for result in rerank_results]
        
        # 归一化重排分数到 0-1 范围
        if rerank_scores:
            min_score = min(rerank_scores)
            max_score = max(rerank_scores)
            if max_score > min_score:
                rerank_scores_normalized = [(s - min_score) / (max_score - min_score) for s in rerank_scores]
            else:
                rerank_scores_normalized = [1.0] * len(rerank_scores)
        else:
            rerank_scores_normalized = []

        # 为文档添加重排分数
        for doc, score, normalized_score in zip(documents, rerank_scores, rerank_scores_normalized):
            doc.metadata["rerank_score"] = float(score)
            doc.metadata["rerank_score_normalized"] = float(normalized_score)

        # 计算融合分数（如果需要）
        if use_original_score:
            for doc, normalized_score in zip(documents, rerank_scores_normalized):
                original_score = doc.metadata.get("relevance_score", 0.5)
                # 融合原始分数和重排分数
                fused_score = original_weight * original_score + (1 - original_weight) * normalized_score
                doc.metadata["fused_score"] = float(fused_score)
            
            # 按融合分数重排
            reranked_docs = sorted(documents, key=lambda doc: doc.metadata["fused_score"], reverse=True)
        else:
            # 只按重排分数重排
            reranked_docs = sorted(documents, key=lambda doc: doc.metadata["rerank_score_normalized"], reverse=True)

        # 记录重排结果
        logger.info(f"重排完成，返回top-{top_k}:")
        for i, doc in enumerate(reranked_docs[:top_k]):
            score_key = "fused_score" if use_original_score else "rerank_score_normalized"
            logger.info(f"  {i}. 分数:{doc.metadata[score_key]:.4f},"
                        f"菜品:{doc.metadata.get('recipe_name', '未知')}")

        return reranked_docs[:top_k]