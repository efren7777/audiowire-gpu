#!/usr/bin/env python3
# load_test.py
import asyncio
import aiohttp
import time

async def test_synthesis(session, text, voice):
    url = "http://localhost:8000/synthesize"
    data = {
        "text": text,
        "voice": voice,
        "chunk_max_len": 400,
        "pause_seconds": 0.1
    }
    async with session.post(url, json=data) as resp:
        return await resp.read()

async def load_test():
    # Long text to really load the GPU
    text = "This is a test. " * 100  # Adjust length as needed
    
    async with aiohttp.ClientSession() as session:
        tasks = []
        # Launch multiple concurrent requests
        for i in range(10):  # 10 concurrent requests
            voice = "emma"  # Use an actual voice from your directory
            tasks.append(test_synthesis(session, text, voice))
        
        start = time.time()
        results = await asyncio.gather(*tasks)
        elapsed = time.time() - start
        
        print(f"Processed {len(tasks)} requests in {elapsed:.2f}s")
        print(f"Average: {elapsed/len(tasks):.2f}s per request")
        
        # Check GPU stats
        async with session.get("http://localhost:8000/stats") as resp:
            stats = await resp.json()
            print(f"GPU Utilization: {stats.get('gpu', {}).get('utilization_percent', 'N/A')}%")

if __name__ == "__main__":
    asyncio.run(load_test())
