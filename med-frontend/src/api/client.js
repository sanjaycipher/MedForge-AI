const API_BASE = '/api'

export async function checkHealth() {
  const res = await fetch(`${API_BASE}/health`)
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`)
  return res.json()
}

export async function diagnoseSingleReport(file) {
  const formData = new FormData()
  formData.append('file', file)
  const res = await fetch(`${API_BASE}/diagnose-report`, {
    method: 'POST',
    body: formData,
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail || `Diagnosis failed (${res.status})`)
  }
  return res.json()
}

export async function diagnoseBatchReports(files) {
  if (files.length === 1) {
    const single = await diagnoseSingleReport(files[0])
    return [single]
  }
  const formData = new FormData()
  files.forEach((file) => formData.append('files', file))
  const res = await fetch(`${API_BASE}/diagnose-batch`, {
    method: 'POST',
    body: formData,
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail || `Batch diagnosis failed (${res.status})`)
  }
  return res.json()
}

export async function fetchSampleReportFile() {
  const res = await fetch(`${API_BASE}/sample-report`)
  if (!res.ok) throw new Error(`Failed to fetch sample report (${res.status})`)
  const blob = await res.blob()
  return new File([blob], 'sample_abnormal_patient_panel.png', { type: 'image/png' })
}
