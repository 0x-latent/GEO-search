import assert from 'node:assert/strict';
import test from 'node:test';
import { isApprover } from '../src/utils/projectIdentity.js';

test('renamed reviewer retains subject slot; same-name different person is denied', () => {
  const slot = { username: 'alice', subject: 'sub-a' };
  assert.equal(isApprover(slot, { username: 'renamed', subject: 'sub-a' }), true);
  assert.equal(isApprover(slot, { username: 'alice', subject: 'sub-b' }), false);
  assert.equal(isApprover({ username: 'alice', subject: '' }, { username: 'alice', owner_key: 'alice' }), false);
});

test('legacy slot matches explicit owner key rather than display username', () => {
  const slot = { username: 'legacy-alice' };
  assert.equal(isApprover(slot, { username: 'renamed', owner_key: 'legacy-alice' }), true);
  assert.equal(isApprover(slot, { username: 'legacy-alice', owner_key: 'portal-sub:another' }), false);
  assert.equal(isApprover(slot, { username: 'legacy-alice' }), false);
  assert.equal(isApprover(undefined, null), false);
});
