# **System Architecture and Writeup**

## **Introduction & Thought Process**

At first, I read the problem a few times to make sure I understood the task properly. Then, I uploaded the JSON file with the companies and analyzed it a little bit. I saw that all the text is in English, which would have been impossible to conclude if there were 100,000 companies.

Then I started to think about a solution as I analyzed the flaws of the BASELINE A and BASELINE B approaches. Sure, BASELINE B might categorize cosmetics instead of packaging suppliers in the example provided, but it doesn’t take away from the fact that it will remove most of the companies that have no correlation with my query. So, I was thinking about combining the two solutions. What if we take only a certain number of companies that were the top matches in the embedding solution, and only send those to an LLM? I thought I was so smart to come up with this, but then I searched on Google and found out that this "technique" is very well known and called Retrieve and Re-Rank. So I started reading more about it and informing myself. Then, I started to implement the solution as simply as possible.

Before starting the implementation, I made sure that the code was structured in my head. Then, I started to implement the functions with the help of an AI tool. Once the core structure was done, I had to think about scalability and which models to use.

Quick summary of my solution: first, I import everything that is needed and set up the API key (there are better APIs, but I chose a free one for this solution). The main part looks like this: read data \-\> preprocessing (where we prepare the dataframe for embedding) \-\> creating the embeddings \-\> processing queries \-\> creating the output file. The query processing has two parts: first, select the “top k” companies by transforming the query into an embedding and applying cosine similarity. Then, take these “top k” candidates and send them to the LLM, finally sorting the matches in decreasing order based on the LLM's confidence score.

There are a few implementation details that I want to point out. In this particular problem with 500 companies, I chose k to be 5, meaning that each query will get the 5 most relevant companies. However, I noticed that if we only select k=5 fits from the embeddings, it is possible that the LLM will flag one as a mismatch, and we will only end up with 4 valid results. This is not ideal, so we need to select more than 5 candidates from the embeddings (in this case, I set the pool size to 2\*k). I came up with this on my own, but then I read that this is also known as oversampling. Also, notice that if we want more accuracy, we need to select more companies to send to the LLM, but this will slow down the execution time. I tried to find a balance between the two.

For the vector embeddings, I used sentence-transformers (all-MiniLM-L6-v2), which I think is a good model for this task. It maps every text to 384 dimensions, so the memory footprint is small here (500 companies, each with 384 dimensions). If we chose a model with more dimensions, the accuracy would increase, but the memory cost would be higher. For the similarity metric, I used cosine similarity, which is a standard, fast, and accurate algorithm.

That was my thought process for this project, below I will also answer individually to each question (although I think I covered most of the ideas already). 

## **3.1 Approach**

I basically went with a two-stage pipeline:

* **Stage 1 (Retrieval):** I preprocess the dataframe and create vector embeddings using sentence-transformers (all-MiniLM-L6-v2). When a new query comes in, I turn it into an embedding and use cosine similarity to grab the initial "top k" raw candidates.  
* **Stage 2 (Re-Ranking):** I take those candidates and pass them to the LLM. I forced the model to return a strict JSON output so it acts as a reliable logical filter. Finally, I sort the successful matches based on the LLM's confidence score in decreasing order.

## **3.2 Tradeoffs**

My main goal was to find a sweet spot between accuracy and execution speed. I also wanted to keep the code simple to read and fairly robust.  

* **Oversampling vs. Latency:** If I need 5 validated companies per query, simply retrieving k=5 from the embeddings is risky; if the LLM flags one as a mismatch, I only end up with 4\. To fix this, I implemented an oversampling strategy (setting the pool size to 2k). This is making the code slower, but it makes it more accurate. For more accuracy, I could make the pool even bigger than 10\.   
* **Memory vs. Accuracy:** For the embeddings, I chose all-MiniLM-L6-v2. It maps every text to 384 dimensions, keeping the memory small. A model with more embeddings would have had a better understanding about the text, but it would have required more memory. So I figured that this would be a balance between memory and accuracy. 

## **3.3 Error Analysis**

* If a company in the JSON lacks a detailed description or core\_offerings, the embedding model in Stage 1 will assign it a low similarity score. Because of this, a perfectly valid company might never make it into the top 2k pool, meaning the LLM never even gets the chance to evaluate it. This might be a problem especially if the query is very niche since there are very few companies that would match it.   
* There is still a problem with the query *"Companies supplying packaging materials for cosmetics"*, as the embedding part will still take some cosmetics packaging companies. This is the reason why I made the pool 2k and sacrificed speed. In the end, there should be enough room for error such that there will be k supplying companies. If not, we can make the 2k pool bigger.   
* A significant flaw I noticed in the raw data pipeline is the lack of entity deduplication. For example, if a company is listed twice under slightly different domains (e.g., rompetrol.ro and rompetrol.com), the system treats them as two completely separate entities. If both are highly relevant to a query, they will both be retrieved by the embedding model and validated by the LLM, effectively eating up two spots in the "top k" results with duplicate information, pushing other valid companies down the list. If there was a rompetrol site for 5 languages or domains, the entire list will consist of 1 company. I think this is very unlikely to happen in this case, and we can update the preprocess part in case there are more companies.  
* Another flow could be if I search such a niche query that there will be no companies in those 500, and even in the 100000\. The answer will probably be 5 companies with very low confidence from the LLM. In this case it would be nice to output something like “We couldn’t find a good match”. 

## **3.4 Scaling**

If the system needed to handle 100,000 companies per query instead of 500, I would change the following:

* **Multilingual Models:** Assuming I wasn't explicitly provided with the guarantee that all text will be in English, I would swap the embedding model for a multilingual one.  
* **Vector Databases:** I would choose a model with fewer dimensions and use specialized vector databases utilizing indexing algorithms like **HNSW (Hierarchical Navigable Small World)** to drop the retrieval complexity from O(N) to O(log N).  
* **Asynchronous LLM Calls:** Currently, the LLM evaluates the oversampled candidates one by one in a for loop. At scale, I would use Python's asyncio to fire parallel API requests for the entire candidate pool simultaneously, drastically reducing the latency of Stage 2\.

## **3.5 Failure Modes**

My system might produce confident but incorrect results (false positives) when the LLM hallucinates or misinterprets a company's marketing jargon. For example, if a software company metaphorically describes itself as "building the architecture of the future," the LLM might confidently misclassify it as a "construction company."

**Production Monitoring:** To detect failures, I would monitor two key signals:

* **Confidence Score Distributions:** If the average confidence score of outputted matches drops heavily, it signals that the embedding retrieval is feeding the LLM poor candidates (Like in the case with supplying and cosmetics). In this case I would maybe make the pool bigger or choose a more powerful embedding model.  
* **API Rate Limits and Latency:** During development, I actually hit a 429 Rate Limit on Groq. That is the reason why I have added a part where It would output this and not error.   
* **Feedback:** If it is possible, I would implement a feedback system, and when a mismatch occurs, I could maybe manually see the problem and fix it. 

