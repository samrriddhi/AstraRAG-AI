import { expect, test } from '@playwright/test';

test('upload, stream, inspect evidence and forget local history', async ({ page }) => {
  await page.route('**/api/models', route => route.fulfill({ json: { data: ['fixture'] } }));
  await page.route('**/api/documents/upload', route => {
    expect(route.request().postDataBuffer()?.toString()).toContain('notes.pdf');
    return route.fulfill({ status: 201, json: { chunks_indexed: 1 } });
  });
  await page.route('**/api/evidence/1?source=notes.pdf', route =>
    route.fulfill({ json: { pages: [3], content: 'Original passage' } }));
  let failed = false;
  await page.route('**/api/chat?stream=true', route => {
    expect(route.request().postDataJSON().messages.length).toBe(1);
    const body = failed ? 'data: "Answer "\r\n\r\ndata: "[Source: notes.pdf, Page: 2, Chunk ID: 1]"'
      : 'event: error\ndata: {"error":"Retry request"}\n\n';
    failed = true;
    return route.fulfill({ body, contentType: 'text/event-stream' });
  });
  await page.goto('/');
  await page.locator('input[type=file]').setInputFiles({
    name: 'notes.pdf', mimeType: 'application/pdf', buffer: Buffer.from('%PDF-1.7'),
  });
  await expect(page.getByRole('status')).toContainText('1 chunks');
  await page.getByRole('textbox').fill('Question');
  const send = page.getByRole('button', {name: 'Send'});
  await send.click();
  await expect(page.getByRole('alert')).toHaveText('Retry request');
  await send.click();
  await page.getByText('Inspect passage').click();
  await expect(page.locator('blockquote')).toContainText('Cited page differs');
  await expect(page.locator('blockquote')).toContainText('Original passage');
  await expect.poll(() => page.evaluate(() => localStorage.getItem('astra:conversation:v1'))).toBeNull();
  await page.getByRole('checkbox').check();
  await expect.poll(() => page.evaluate(() => localStorage.getItem('astra:conversation:v1'))).toContain('notes.pdf');
  await page.reload();
  await expect(page.getByText('Inspect passage')).toBeVisible();
  await page.getByText('Clear chat').click();
  await expect(page.getByText('Ask your documents', {exact:true})).toBeVisible();
  await page.getByRole('checkbox').uncheck();
  await expect.poll(() => page.evaluate(() => localStorage.getItem('astra:conversation:v1'))).toBeNull();
});
