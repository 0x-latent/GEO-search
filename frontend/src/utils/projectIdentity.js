// New approval slots bind immutable portal subjects; legacy slots use the
// reviewed ownership key returned separately from the display username.
export function isApprover(step, user) {
  if (!step || !user) return false;
  if (Object.hasOwn(step, 'subject')) return Boolean(step.subject) && step.subject === user.subject;
  return Boolean(user.owner_key) && step.username === user.owner_key;
}
