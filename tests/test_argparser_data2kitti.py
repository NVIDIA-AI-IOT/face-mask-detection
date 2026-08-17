import sys
import unittest
from unittest.mock import patch

from data_utils.argparser_data2kitti import argparser_data2kitti


class TestArgparserData2Kitti(unittest.TestCase):
    def _args(self, extras):
        return ['data2kitti.py', '--kaggle-dataset-path', '/tmp',
                '--kitti-base-path', '/tmp'] + extras

    def test_no_mode_flag_raises_error(self):
        with patch.object(sys, 'argv', self._args([])):
            parser = argparser_data2kitti()
            with self.assertRaises(SystemExit):
                parser.make_args()

    def test_train_flag_allowed(self):
        with patch.object(sys, 'argv', self._args(['--train'])):
            parser = argparser_data2kitti()
            args = parser.make_args()
            self.assertTrue(args.train)

    def test_val_flag_allowed(self):
        with patch.object(sys, 'argv', self._args(['--val'])):
            parser = argparser_data2kitti()
            args = parser.make_args()
            self.assertTrue(args.val)

    def test_check_labels_flag_allowed(self):
        with patch.object(sys, 'argv', self._args(['--check_labels'])):
            parser = argparser_data2kitti()
            args = parser.make_args()
            self.assertTrue(args.check_labels)
