// Administration: how JüNA sends email, and one email to every user.

import { useEffect, useRef, useState, type FormEvent } from 'react';
import { ArrowLeft, CircleCheck, TriangleAlert } from 'lucide-react';
import { getMail, isSignedOut, reasonFor, saveMail, sendAnnouncement, sendTestMail, type Delivery, type Mail } from './api';
import { Confirm } from './ui';

type Result = { news?: string; problem?: string };
const people = (count: number) => count === 1 ? '1 user' : `${count} users`;

export function Admin({ onExpired, onBack }: { onExpired: () => void; onBack: () => void }) {
  const [mail, setMail] = useState<Mail | null>(null);
  const [busy, setBusy] = useState(false);
  const [settingsResult, setSettingsResult] = useState<Result>({});
  const [announcementResult, setAnnouncementResult] = useState<Result>({});
  const [confirming, setConfirming] = useState(false);
  const heading = useRef<HTMLHeadingElement>(null);
  const announcement = useRef<HTMLFormElement>(null);
  // Arriving here moves the focus too, so a screen reader starts with the new page.
  useEffect(() => heading.current!.focus(), []);

  /** Does one thing at a time, and shows below its form how it ended. */
  const run = async (show: (result: Result) => void, work: () => Promise<Result>) => {
    setBusy(true);
    show({});
    try {
      show(await work());
    } catch (error) {
      if (isSignedOut(error)) onExpired();
      else show({ problem: reasonFor(error) });
    } finally {
      setBusy(false);
    }
  };
  useEffect(() => void run(setSettingsResult, async () => { setMail(await getMail()); return {}; }), []);

  const missed = ({ failed }: Delivery) => failed.length ? `These addresses did not get the email: ${failed.join(', ')}.` : undefined;

  const save = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    const text = (name: string) => String(fields.get(name)).trim();
    const test = (event.nativeEvent as SubmitEvent).submitter?.id === 'save-and-test';
    void run(setSettingsResult, async () => {
      setMail(await saveMail({
        server: text('server'), port: Number(text('port')), sender: text('sender'), alert_recipients: text('alert_recipients'),
        notify_new_users: fields.has('notify_new_users'), notify_problems: fields.has('notify_problems'),
      }));
      if (!test) return { news: 'The settings were saved.' };
      try {
        const delivery = await sendTestMail();
        return { news: `The settings were saved, and a test email was sent to ${delivery.sent.join(', ')}.`, problem: missed(delivery) };
      } catch (error) {
        if (isSignedOut(error)) throw error;
        return { news: 'The settings were saved.', problem: `The test email was not sent. ${reasonFor(error)}` };
      }
    });
  };

  const announce = () => {
    setConfirming(false);
    const fields = new FormData(announcement.current!);
    void run(setAnnouncementResult, async () => {
      const delivery = await sendAnnouncement(String(fields.get('subject')).trim(), String(fields.get('text')));
      announcement.current?.reset(); // so that it is not sent a second time by mistake
      return { news: `The announcement was sent to ${people(delivery.sent.length)}.`, problem: missed(delivery) };
    });
  };

  return <div className="page"><div className="column profile">
    <button type="button" className="button small" onClick={onBack}><ArrowLeft aria-hidden />Back to chat</button>
    <h1 ref={heading} tabIndex={-1}>Administration</h1>

    <h2 id="mail-heading">Email</h2>
    {mail && <form className="fields" aria-labelledby="mail-heading" onSubmit={save}>
      <p className="note">All fields are required.</p>
      <div>
        <label htmlFor="mail-server">Mail server</label>
        <input id="mail-server" name="server" defaultValue={mail.server} required maxLength={253} pattern="[A-Za-z0-9.\-]+" title="A server name, such as mail.fz-juelich.de"
          autoComplete="off" autoCapitalize="none" autoCorrect="off" spellCheck={false} />
      </div>
      <div>
        <label htmlFor="mail-port">Port</label>
        <input id="mail-port" name="port" type="number" defaultValue={mail.port} required min={1} max={65535} aria-describedby="mail-port-hint" />
        <p className="note" id="mail-port-hint">The FZJ server needs no login on port 25. Its port 587 asks for one, which JüNA does not support.</p>
      </div>
      <div>
        <label htmlFor="mail-sender">Sender address</label>
        <input id="mail-sender" name="sender" type="email" defaultValue={mail.sender} required pattern=".+@fz-juelich\.de" title="An address that ends in @fz-juelich.de"
          autoComplete="off" aria-describedby="mail-sender-hint" />
        <p className="note" id="mail-sender-hint">Must end in @fz-juelich.de. Replies from users go to this address.</p>
      </div>
      <div>
        <label htmlFor="mail-recipients">Administrator email</label>
        <input id="mail-recipients" name="alert_recipients" type="email" multiple defaultValue={mail.alert_recipients} required
          autoComplete="off" aria-describedby="mail-recipients-hint" />
        <p className="note" id="mail-recipients-hint">Receives the alerts. Separate several addresses with commas.</p>
      </div>
      <fieldset>
        <legend>Send an alert when</legend>
        <label><input type="checkbox" name="notify_new_users" defaultChecked={mail.notify_new_users} />someone signs in for the first time</label>
        <label><input type="checkbox" name="notify_problems" defaultChecked={mail.notify_problems} />the server has a problem (at most one email per hour)</label>
      </fieldset>
      <div className="row">
        <button type="submit" className="button primary" disabled={busy}>Save</button>
        <button type="submit" id="save-and-test" className="button" disabled={busy}>Save and send a test email</button>
      </div>
    </form>}
    <Outcome {...settingsResult} />

    <h2 id="announcement-heading">Announcement</h2>
    {mail && !mail.configured && <p className="note">Save the email settings first.</p>}
    {mail?.configured && <form ref={announcement} className="fields" aria-labelledby="announcement-heading"
      onSubmit={event => { event.preventDefault(); setConfirming(true); }}>
      <p className="note">One email to every user with an email address. They do not see each other’s addresses.</p>
      <div>
        <label htmlFor="announcement-subject">Subject</label>
        <input id="announcement-subject" name="subject" required maxLength={200} pattern=".*\S.*" title="A subject" autoComplete="off" />
      </div>
      <div>
        <label htmlFor="announcement-text">Message</label>
        <textarea id="announcement-text" name="text" required maxLength={20000} />
      </div>
      <button type="submit" className="button" disabled={busy || !mail.user_count}>Send to {people(mail.user_count)}</button>
    </form>}
    <Outcome {...announcementResult} />

    {confirming && <Confirm title={`Send this to ${people(mail!.user_count)}?`} action="Send" onClose={() => setConfirming(false)}
      text="An email cannot be called back." onConfirm={announce} />}
  </div></div>;
}

function Outcome({ news, problem }: Result) {
  return <>
    <p className="notice" role="status">{news && <><CircleCheck aria-hidden />{news}</>}</p>
    {problem && <p className="problem" role="alert"><TriangleAlert aria-hidden />{problem}</p>}
  </>;
}
