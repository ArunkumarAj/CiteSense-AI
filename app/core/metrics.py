from typing import Dict, List
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from .config import get_settings

class MetricsEvaluator:
    def __init__(self):
        s = get_settings()
        self.llm = ChatGroq(groq_api_key=s.GROQ_API_KEY, model_name=s.GROQ_MODEL)
    async def evaluate(self, query: str, answer: str, citations: List[Dict]) -> Dict:
        retrieved_documents = []
        for c in citations[:5]:
            retrieved_documents.append({"content": str(c), "metadata": {}})
        context = "\n\n".join([d["content"] for d in retrieved_documents]) if retrieved_documents else "No documents retrieved."
        retrieval = await self._eval_retrieval(query, retrieved_documents)
        context_q = await self._eval_context(query, context)
        gen = await self._eval_generation(query, answer, context)
        faithful = await self._eval_faithfulness(query, answer, context)
        e2e = await self._eval_e2e(query, answer, context, retrieved_documents)
        return {
            "query": query,
            "retrieval": retrieval,
            "context": context_q,
            "generation": gen,
            "faithfulness": faithful,
            "e2e": e2e,
        }
    async def _eval_retrieval(self, query: str, docs: List[Dict]) -> Dict[str, float]:
        doc_texts = []
        for i, d in enumerate(docs[:5]):
            content = str(d.get("content", ""))[:500]
            doc_texts.append(f"Document {i+1} (rank {i+1}):\n{content}")
        prompt = f"You evaluate retrieval. Query: {query}\nDocs:\n" + "\n\n".join(doc_texts) + "\nReturn JSON {\"relevance_scores\":[0/1 x5],\"reasoning\":\"...\"}"
        r = await self.llm.ainvoke([HumanMessage(content=prompt)])
        import json, re
        t = r.content
        m = re.search(r'\{[^{}]*"relevance_scores"[^{}]*\}', t, re.DOTALL)
        obj = json.loads(m.group()) if m else json.loads(t)
        scores = obj.get("relevance_scores", [0]*len(docs[:5]))
        k = len(scores)
        recall = sum(scores)/k if k>0 else 0.0
        hit = 1.0 if any(scores) else 0.0
        fr = None
        for i, s in enumerate(scores):
            if s==1:
                fr = i+1
                break
        mrr = 1.0/ fr if fr else 0.0
        return {"recall@k": recall, "hit_rate": hit, "mrr": mrr, "relevance_scores": scores, "reasoning": obj.get("reasoning","")}
    async def _eval_context(self, query: str, context: str) -> Dict[str, float]:
        prev = context[:2000] + ("..." if len(context)>2000 else "")
        prompt = f"Evaluate retrieved context for query.\nQuery: {query}\nContext:\n{prev}\nReturn JSON {{\"context_relevance\":0-1,\"context_completeness\":0-1,\"context_redundancy\":0-1,\"reasoning\":\"...\"}}"
        r = await self.llm.ainvoke([HumanMessage(content=prompt)])
        import json, re
        t = r.content
        m = re.search(r'\{[^{}]*"context_relevance"[^{}]*\}', t, re.DOTALL)
        obj = json.loads(m.group()) if m else json.loads(t)
        return {
            "context_relevance": float(obj.get("context_relevance",0.0)),
            "context_completeness": float(obj.get("context_completeness",0.0)),
            "context_redundancy": float(obj.get("context_redundancy",0.0)),
            "reasoning": obj.get("reasoning",""),
        }
    async def _eval_generation(self, query: str, answer: str, context: str) -> Dict[str, float]:
        cp = context[:1500] + ("..." if len(context)>1500 else "")
        ap = answer[:1000] + ("..." if len(answer)>1000 else "")
        prompt = f"Evaluate generated answer in RAG.\nQuery:{query}\nContext:\n{cp}\nAnswer:\n{ap}\nReturn JSON {{\"answer_relevance\":0-1,\"answer_correctness\":0-1,\"answer_completeness\":0-1,\"reasoning\":\"...\"}}"
        r = await self.llm.ainvoke([HumanMessage(content=prompt)])
        import json, re
        t = r.content
        m = re.search(r'\{[^{}]*"answer_relevance"[^{}]*\}', t, re.DOTALL)
        obj = json.loads(m.group()) if m else json.loads(t)
        return {
            "answer_relevance": float(obj.get("answer_relevance",0.0)),
            "answer_correctness": float(obj.get("answer_correctness",0.0)),
            "answer_completeness": float(obj.get("answer_completeness",0.0)),
            "reasoning": obj.get("reasoning",""),
        }
    async def _eval_faithfulness(self, query: str, answer: str, context: str) -> Dict[str, float]:
        cp = context[:2000] + ("..." if len(context)>2000 else "")
        ap = answer[:1000] + ("..." if len(answer)>1000 else "")
        prompt = f"Evaluate faithfulness of RAG answer.\nQuery:{query}\nContext:\n{cp}\nAnswer:\n{ap}\nReturn JSON {{\"faithfulness\":0-1,\"hallucination_score\":0-1,\"reasoning\":\"...\",\"unsupported_claims\":[\"...\"]}}"
        r = await self.llm.ainvoke([HumanMessage(content=prompt)])
        import json, re
        t = r.content
        m = re.search(r'\{[^{}]*"faithfulness"[^{}]*\}', t, re.DOTALL)
        obj = json.loads(m.group()) if m else json.loads(t)
        return {
            "faithfulness": float(obj.get("faithfulness",0.0)),
            "hallucination_score": float(obj.get("hallucination_score",0.0)),
            "reasoning": obj.get("reasoning",""),
            "unsupported_claims": obj.get("unsupported_claims",[]),
        }
    async def _eval_e2e(self, query: str, answer: str, context: str, docs: List[Dict]) -> Dict[str, float]:
        cp = context[:1500] + ("..." if len(context)>1500 else "")
        ap = answer[:1000] + ("..." if len(answer)>1000 else "")
        num = len(docs)
        prompt = f"Evaluate overall usefulness of RAG.\nQuery:{query}\nDocs:{num}\nContext:\n{cp}\nAnswer:\n{ap}\nReturn JSON {{\"overall_usefulness\":0-1,\"reasoning\":\"...\"}}"
        r = await self.llm.ainvoke([HumanMessage(content=prompt)])
        import json, re
        t = r.content
        m = re.search(r'\{[^{}]*"overall_usefulness"[^{}]*\}', t, re.DOTALL)
        obj = json.loads(m.group()) if m else json.loads(t)
        return {
            "overall_usefulness": float(obj.get("overall_usefulness",0.0)),
            "reasoning": obj.get("reasoning",""),
        }

