import { readFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { calibrateWakeWeights, parseCalibrationJsonl } from '../src/group/calibration.js';

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const inputPath = process.argv[2];
  if (!inputPath) {
    console.error('用法: node dist/scripts/calibrate-wake.mjs <samples.jsonl>');
    process.exit(1);
  }
  const content = await readFile(inputPath, 'utf8');
  const samples = parseCalibrationJsonl(content);
  const result = calibrateWakeWeights(samples);
  console.log(JSON.stringify({
    chatting: {weights: result.weights, bias: result.bias},
    metrics: result.metrics,
  }, null, 2));
}
