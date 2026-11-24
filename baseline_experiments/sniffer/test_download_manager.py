from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from .orchestrate import DownloadManager


class DownloadManagerTests(unittest.TestCase):
    def test_failed_download_restarts_after_backoff_and_then_completes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = Mock(pid=1), Mock(pid=2)
            first.poll.return_value = None
            second.poll.return_value = None
            manager = DownloadManager(root/'frozen.json', root/'download.log', root,
                                      attempts=2, retry_seconds=60)
            with patch('baseline_experiments.sniffer.orchestrate.subprocess.Popen',
                       side_effect=[first, second]) as launch:
                manager.tick(0)
                first.poll.return_value = 1
                manager.tick(10)
                manager.tick(69)
                self.assertEqual(launch.call_count, 1)
                manager.tick(70)
                self.assertEqual(launch.call_count, 2)
                command = launch.call_args.args[0]
                self.assertEqual(command[command.index('--config')+1], str(root/'frozen.json'))
                second.poll.return_value = 0
                manager.tick(71)
                manager.tick(100)
                self.assertTrue(manager.complete)
                self.assertEqual(launch.call_count, 2)
                manager.close()

    def test_retry_exhaustion_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child = Mock(pid=3)
            child.poll.return_value = 1
            manager = DownloadManager(root/'config.json',root/'download.log',root,attempts=1)
            with patch('baseline_experiments.sniffer.orchestrate.subprocess.Popen',return_value=child):
                manager.tick(0)
                with self.assertRaisesRegex(RuntimeError, 'failed after 1 attempts'):
                    manager.tick(1)
                manager.close()


if __name__ == '__main__':
    unittest.main()
