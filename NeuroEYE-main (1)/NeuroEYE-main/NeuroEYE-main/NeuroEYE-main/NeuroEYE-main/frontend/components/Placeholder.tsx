export default function Placeholder({ title, step, description }: { title: string; step: number; description: string }) {
  return (
    <>
      <h1>{title}</h1>
      <p className="sub">{description}</p>
      <div className="card pending">
        <span className="badge">Coming in Step {step}</span>
        <p>This page is scaffolded and wired into the navigation. Its logic is built in Step {step} of the guide.</p>
      </div>
    </>
  );
}
