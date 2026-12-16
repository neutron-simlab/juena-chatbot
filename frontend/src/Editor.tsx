// The code editor for files of a conversation: Ace, the editor of Streamlit's file panel.
// It is large, so the page loads this file only when someone edits.

import { useEffect, useRef } from 'react';
import ace from 'ace-builds';
// Only these languages are bundled. Ace would fetch any other one from a server we do not have.
import 'ace-builds/src-noconflict/mode-python';
import 'ace-builds/src-noconflict/mode-json';
import 'ace-builds/src-noconflict/mode-markdown';
import 'ace-builds/src-noconflict/mode-javascript';
import 'ace-builds/src-noconflict/mode-typescript';
import 'ace-builds/src-noconflict/mode-sh';
import 'ace-builds/src-noconflict/mode-yaml';
import 'ace-builds/src-noconflict/mode-html';
import 'ace-builds/src-noconflict/mode-css';
import 'ace-builds/src-noconflict/mode-latex';
import 'ace-builds/src-noconflict/theme-textmate';
import 'ace-builds/src-noconflict/theme-one_dark';
import { useDark } from './scheme';

const LANGUAGES: Record<string, string> = {
  py: 'python', json: 'json', ipynb: 'json', md: 'markdown', js: 'javascript', ts: 'typescript',
  sh: 'sh', yaml: 'yaml', yml: 'yaml', html: 'html', css: 'css', tex: 'latex',
};

export default function Editor({ path, text, label, onChange }: {
  path: string; text: string; label: string; onChange: (text: string) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const editor = useRef<ace.Ace.Editor | null>(null);
  const changed = useRef(onChange);
  changed.current = onChange;
  const dark = useDark();

  useEffect(() => {
    const instance = ace.edit(host.current!, {
      value: text, showPrintMargin: false, fontSize: 13, tabSize: 4, useSoftTabs: true, wrap: true, useWorker: false,
      // Tab indents inside the editor. Escape leaves it, so the keyboard can move on.
      enableKeyboardAccessibility: true, textInputAriaLabel: label,
    });
    instance.session.setMode(`ace/mode/${LANGUAGES[path.split('.').pop()!.toLowerCase()] ?? 'text'}`);
    instance.session.on('change', () => changed.current(instance.getValue()));
    editor.current = instance;
    instance.focus();
    const resize = new ResizeObserver(() => instance.resize());
    resize.observe(host.current!);
    return () => { resize.disconnect(); instance.destroy(); editor.current = null; };
  }, []);

  useEffect(() => editor.current!.setTheme(dark ? 'ace/theme/one_dark' : 'ace/theme/textmate'), [dark]);
  // Only a change from outside, such as Discard, replaces the text; typing never does.
  useEffect(() => { if (editor.current!.getValue() !== text) editor.current!.setValue(text, -1); }, [text]);

  return <div ref={host} className="file-editor" />;
}
