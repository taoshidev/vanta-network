"""
RateLimiter under concurrency: order handlers run in a thread pool, so is_allowed must never let more requests
through than the window allows.
"""
import threading
import unittest

from shared_objects.rate_limiter import RateLimiter


class TestRateLimiterIsAtomic(unittest.TestCase):

    def test_concurrent_requests_never_exceed_the_limit(self):
        limiter = RateLimiter(max_requests_per_window=50, rate_limit_window_duration_seconds=60)
        allowed = []
        lock = threading.Lock()

        def hammer():
            for _ in range(200):
                ok, _ = limiter.is_allowed("hotkey")
                if ok:
                    with lock:
                        allowed.append(1)

        threads = [threading.Thread(target=hammer) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(allowed), 50)



if __name__ == "__main__":
    unittest.main()
