export function Notice({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="card notice" role="status">
      <h2>{title}</h2>
      <p>{children}</p>
    </div>
  );
}
