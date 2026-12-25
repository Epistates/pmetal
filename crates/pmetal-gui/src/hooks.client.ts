import type { HandleClientError } from '@sveltejs/kit/hooks';

export const handleError: HandleClientError = ({ error }) => {
  console.error('PMetal navigation failed', error);
  if (error instanceof Error) return { message: error.message };
};
