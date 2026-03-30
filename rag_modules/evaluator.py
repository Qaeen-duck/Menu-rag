from sentence_transformers import CrossEncoder, SentenceTransformer, util
from typing import List
import numpy as np
import logging

logger = logging.getLogger(__name__)

class WeakSupervisedEvaluator:
    """
    使用多模型弱监督评估 BGE 重排后的检索结果
    """

    def __init__(self,
                 cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        logger.info(f"加载 Cross-Encoder: {cross_encoder_model}")
        self.cross_encoder = CrossEncoder(cross_encoder_model)

        logger.info(f"加载 Embedding 模型: {embedding_model}")
        self.embed_model = SentenceTransformer(embedding_model)

    def evaluate(
        self,
        query: str,
        retrieved_docs: List,
        threshold: float = 0.5,
        batch_size: int = 8
    ) -> dict:
        """
        返回弱监督 Precision / avg_score / relevant_count
        """

        if not retrieved_docs:
            return {"precision": 0.0, "avg_score": 0.0, "relevant_count": 0}

        logger.info(f"开始弱监督评估，文档数: {len(retrieved_docs)}")

        # Step 1: 构造 query-doc pairs
        pairs = [(query, doc.page_content[:200]) for doc in retrieved_docs]  # 截断

        # Step 2: Cross-Encoder 打分
        ce_scores = []
        for i in range(0, len(pairs), batch_size):
            batch_pairs = pairs[i:i+batch_size]
            batch_scores = self.cross_encoder.predict(batch_pairs)
            ce_scores.extend(batch_scores)

        # Step 3: Embedding 相似度打分
        query_emb = self.embed_model.encode(query, convert_to_tensor=True)
        doc_texts = [doc.page_content[:200] for doc in retrieved_docs]
        doc_embs = self.embed_model.encode(doc_texts, convert_to_tensor=True)
        cosine_scores = util.cos_sim(query_emb, doc_embs).cpu().numpy()[0]

        # Step 4: 融合分数
        scores = (np.array(ce_scores) + np.array(cosine_scores)) / 2.0

        # Step 5: 归一化到 0~1
        scores = self._normalize_scores(scores)

        # Step 6: 计算 Precision
        relevant_count = np.sum(scores >= threshold)
        precision = relevant_count / len(scores)
        avg_score = float(np.mean(scores))

        # Step 7: 输出详细信息（可选）
        for idx, score in enumerate(scores):
            logger.info(f"文档 {idx+1}/{len(scores)}: weak_score={score:.4f}")

        return {
            "precision": precision,
            "avg_score": avg_score,
            "relevant_count": int(relevant_count)
        }

    def _normalize_scores(self, scores):
        scores = np.array(scores)
        min_val = scores.min()
        max_val = scores.max()
        if max_val - min_val < 1e-6:
            return np.zeros_like(scores)
        return (scores - min_val) / (max_val - min_val)