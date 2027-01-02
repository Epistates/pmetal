export type ToastKind = 'success' | 'info' | 'warning' | 'error';

export interface ToastItem {
  id: string;
  kind: ToastKind;
  title: string;
  detail?: string;
}

class ToastStore {
  items = $state<ToastItem[]>([]);
  private timers = new Map<string, ReturnType<typeof setTimeout>>();

  push(input: { kind: ToastKind; title: string; detail?: string; durationMs?: number }): string {
    const id =
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `toast-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const next: ToastItem = { id, kind: input.kind, title: input.title, detail: input.detail };
    this.items = [...this.items.slice(-4), next];
    const duration = input.durationMs ?? (input.kind === 'error' ? 6000 : 3200);
    if (duration > 0 && typeof setTimeout !== 'undefined') {
      const t = setTimeout(() => this.dismiss(id), duration);
      this.timers.set(id, t);
    }
    return id;
  }

  success(title: string, detail?: string) {
    return this.push({ kind: 'success', title, detail });
  }

  info(title: string, detail?: string) {
    return this.push({ kind: 'info', title, detail });
  }

  warning(title: string, detail?: string) {
    return this.push({ kind: 'warning', title, detail });
  }

  error(title: string, detail?: string) {
    return this.push({ kind: 'error', title, detail });
  }

  dismiss(id: string) {
    const timer = this.timers.get(id);
    if (timer) {
      clearTimeout(timer);
      this.timers.delete(id);
    }
    this.items = this.items.filter((t) => t.id !== id);
  }
}

export const toastStore = new ToastStore();
