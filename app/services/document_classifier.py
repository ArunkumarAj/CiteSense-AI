from typing import Tuple
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from ..core.config import get_settings

class DocumentClassifier:
    def __init__(self):
        s = get_settings()
        self.llm = ChatGroq(groq_api_key=s.GROQ_API_KEY, model_name=s.GROQ_MODEL)
    async def classify_text(self, text: str) -> Tuple[str, str, str]:
        sample = text[:2000]
        prompt = f"Classify the document into a category and index name.\nText:\n{sample}\nReturn JSON {{\"category\":\"Loan_Agreement|Policy|General\",\"index_name\":\"home_loan_agreement_index|vehicle_loan_agreement_index|general_index\"}}"
        r = await self.llm.ainvoke([HumanMessage(content=prompt)])
        import json, re
        t = r.content
        m = re.search(r'\{[^{}]*"category"[^{}]*\}', t, re.DOTALL)
        obj = json.loads(m.group()) if m else json.loads(t)
        category = obj.get("category", "General")
        index_name = obj.get("index_name", "general_index")
        key = f"{category}/{index_name}"
        return key, category, index_name

