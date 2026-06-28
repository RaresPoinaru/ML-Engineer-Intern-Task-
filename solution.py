import pandas as pd
import numpy as np
import os
import json
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq

os.environ["GROQ_API_KEY"] = os.environ.get("GROQ_API_KEY", "YOUR_GROQ_API_KEY")
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def prepare_text_for_embedding(row):
    parts = []

    if pd.notna(row.get('operational_name')):
        parts.append(str(row['operational_name']))
    if pd.notna(row.get('description')):
        parts.append(str(row['description']))

    core_off = row.get('core_offerings')
    if isinstance(core_off, list) and len(core_off) > 0:
        parts.append(", ".join(core_off))

    target_mkts = row.get('target_markets')
    if isinstance(target_mkts, list) and len(target_mkts) > 0:
        parts.append(", ".join(target_mkts))

    return " | ".join(parts)

def retrieve_top_k(query, df, model, embeddings, k=20):

    query_embedding = model.encode([query])
    similarities = cosine_similarity(query_embedding, embeddings)[0]

    top_indices = np.argsort(similarities)[::-1][:k]

    return df.iloc[top_indices].copy()

def llm_evaluate_company(query, company_data):

    prompt = f"""
    You are an expert business analyst.
    A user is searching for companies that match this exact query: "{query}"

    Here is the profile of a candidate company:
    {json.dumps(company_data, indent=2)}

    Does this company meaningfully satisfy the constraints implied by the query?
    Respond in valid JSON format ONLY, exactly like this:
    {{
        "is_match": true,
        "confidence": 85,
        "reasoning": "A short 1-sentence explanation of why it matches or fails."
    }}
    """

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            response_format={ "type": "json_object" },
            messages=[
                {"role": "system", "content": "You are a helpful data processing assistant designed to output only JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0
        )

        return json.loads(response.choices[0].message.content)
    except Exception as e:
        print(f"Eroare la procesarea firmei cu LLM: {e}")
        return {"is_match": False, "confidence": 0, "reasoning": "Error in API response."}

def process_query(query, df, model, embeddings, top_k):
    top_candidates = retrieve_top_k (query, df, model, embeddings, k=top_k*2)

    final_results = []
    for _, row in top_candidates.iterrows():
        company_dict = {}
        for k, v in row.to_dict().items():
            if isinstance(v, (list, dict)):
                company_dict[k] = v
            elif pd.notna(v):
                company_dict[k] = v

        evaluation = llm_evaluate_company(query, company_dict)

        if evaluation.get("is_match"):
            final_results.append({
                "company": company_dict.get("operational_name", "Unknown"),
                "website": company_dict.get("website", "Unknown"),
                "confidence": evaluation.get("confidence"),
                "reasoning": evaluation.get("reasoning")
            })
        if len(final_results) >= top_k:
            break

    final_results = sorted(final_results, key=lambda x: x.get("confidence", 0), reverse=True)
    return final_results

if __name__ == "__main__":
    df = pd.read_json("companies.jsonl", lines=True)
    df['combined_text'] = df.apply(prepare_text_for_embedding, axis=1)

    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    company_embeddings = embedding_model.encode(df['combined_text'].tolist(), show_progress_bar=True)

    queries = [
        "Logistic companies in Romania",
        "Public software companies with more than 1,000 employees.",
        "Food and beverage manufacturers in France",
        "Companies that could supply packaging materials for a direct-to-consumer cosmetics brand",
        "Construction companies in the United States with revenue over $50 million",
        "Pharmaceutical companies in Switzerland",
        "B2B SaaS companies providing HR solutions in Europe",
        "Clean energy startups founded after 2018 with fewer than 200 employees",
        "Fast-growing fintech companies competing with traditional banks in Europe.",
        "E-commerce companies using Shopify or similar platforms",
        "Renewable energy equipment manufacturers in Scandinavia",
        "Companies that manufacture or supply critical components for electric vehicle battery production"
    ]

    all_results = {}

    for q in queries:
        matches = process_query(q, df, embedding_model, company_embeddings, top_k=5)
        all_results[q] = matches

    output_filename = "qualified_companies.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)