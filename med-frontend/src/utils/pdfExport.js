import { jsPDF } from 'jspdf'

export function exportClinicalPdf(report) {
  if (!report) return

  const doc = new jsPDF({ unit: 'pt', format: 'a4' })
  const pageWidth = doc.internal.pageSize.getWidth()
  const pageHeight = doc.internal.pageSize.getHeight()
  const margin = 42
  const maxWidth = pageWidth - margin * 2
  let y = 48

  const ensureSpace = (needed = 40) => {
    if (y + needed > pageHeight - 48) {
      doc.addPage()
      y = 48
    }
  }

  const addHeading = (text, color = [15, 23, 42]) => {
    ensureSpace(30)
    doc.setFont('helvetica', 'bold')
    doc.setFontSize(12)
    doc.setTextColor(...color)
    doc.text(text, margin, y)
    y += 6
    doc.setDrawColor(203, 213, 225)
    doc.line(margin, y, pageWidth - margin, y)
    y += 14
  }

  const addWrapped = (text, size = 9.5, bold = false, color = [30, 41, 59]) => {
    doc.setFont('helvetica', bold ? 'bold' : 'normal')
    doc.setFontSize(size)
    doc.setTextColor(...color)
    const lines = doc.splitTextToSize(String(text), maxWidth)
    lines.forEach((line) => {
      ensureSpace(14)
      doc.text(line, margin, y)
      y += 13
    })
    y += 3
  }

  // Title Banner
  doc.setFillColor(15, 118, 110)
  doc.rect(0, 0, pageWidth, 64, 'F')
  doc.setFont('helvetica', 'bold')
  doc.setFontSize(16)
  doc.setTextColor(255, 255, 255)
  doc.text('MedForge AI — Clinical Consultation Summary', margin, 32)
  doc.setFont('helvetica', 'normal')
  doc.setFontSize(9.5)
  const { extraction, biochemistry, diagnosis, filename } = report
  doc.text(
    `Report: ${filename}  |  Age: ${extraction.patient_age ?? 'N/A'}  |  Sex: ${extraction.patient_sex ?? 'N/A'}  |  Date: ${extraction.report_date ?? 'N/A'}`,
    margin,
    50,
  )
  y = 84

  // Panic Alerts
  const panicAlerts = biochemistry?.panic_alerts ?? []
  if (panicAlerts.length > 0) {
    addHeading('CRITICAL PANIC ALERTS', [185, 28, 28])
    panicAlerts.forEach((alert) => {
      addWrapped(
        `${alert.biomarker}: ${alert.value} ${alert.unit} (${alert.threshold}) — ${alert.action}`,
        9.5,
        true,
        [185, 28, 28],
      )
    })
  }

  // Clinical Summary
  addHeading('1. Clinical Summary')
  addWrapped(diagnosis.clinical_summary)

  // Biomarker Panel
  addHeading('2. Extracted Biomarker Panel')
  extraction.biomarkers.forEach((b) => {
    const ref =
      b.reference_low != null && b.reference_high != null
        ? `${b.reference_low} - ${b.reference_high}`
        : b.reference_high != null
          ? `< ${b.reference_high}`
          : b.reference_low != null
            ? `> ${b.reference_low}`
            : 'N/A'
    const isAbnormal = b.flag !== 'NORMAL'
    addWrapped(
      `• ${b.test_name} (${b.category}): ${b.value} ${b.unit}  [Ref: ${ref}]  —  ${b.flag}`,
      9.2,
      isAbnormal,
      isAbnormal ? [180, 83, 9] : [30, 41, 59],
    )
  })

  // Drug Contraindications
  const locks = biochemistry?.drug_contraindications ?? []
  if (locks.length > 0) {
    addHeading('3. Organ-Function Contraindication Locks', [185, 28, 28])
    locks.forEach((lock) => {
      addWrapped(
        `[${lock.severity}] ${lock.drugs.join(', ')} — Trigger: ${lock.trigger_biomarker} (${lock.trigger_value}) | ${lock.recommendation}`,
        9.2,
        true,
        lock.severity === 'BLOCKED' ? [185, 28, 28] : [180, 83, 9],
      )
    })
  }

  // Pathophysiology
  addHeading('4. Pathophysiology ("Why It Happened")')
  diagnosis.pathophysiology_breakdown.forEach((item) => addWrapped(`• ${item}`))

  // Differential Diagnoses
  addHeading('5. Ranked Differential Diagnoses')
  diagnosis.differential_diagnoses.forEach((dx, idx) => {
    addWrapped(`${idx + 1}. ${dx.condition} (${dx.confidence_percent}% confidence)`, 9.5, true)
    addWrapped(`   Rationale: ${dx.rationale}`)
    if (dx.confirmatory_tests?.length) {
      addWrapped(`   Confirmatory Tests: ${dx.confirmatory_tests.join('; ')}`)
    }
  })

  // Guideline Pharmacotherapy
  addHeading('6. Guideline-Aligned Pharmacotherapy (Physician Review)')
  diagnosis.guideline_pharmacotherapy.forEach((med) => {
    addWrapped(`${med.generic_name} (${med.drug_class})`, 9.5, true, [15, 118, 110])
    addWrapped(`   Mechanism: ${med.mechanism_of_action}`)
    addWrapped(`   Regimen: ${med.standard_adult_starting_regimen}`)
    addWrapped(`   Monitoring: ${med.monitoring_parameters}`)
    addWrapped(`   Safety Check: ${med.contraindication_verification}`)
  })

  // Nutrition & Follow-Up
  addHeading('7. Nutrition, Lifestyle & Follow-Up Plan')
  diagnosis.treatment_and_lifestyle_plan.nutrition.forEach((n) => addWrapped(`• Nutrition: ${n}`))
  addWrapped(`• Hydration: ${diagnosis.treatment_and_lifestyle_plan.hydration}`)
  diagnosis.treatment_and_lifestyle_plan.sleep_and_activity.forEach((s) => addWrapped(`• Lifestyle: ${s}`))
  addWrapped(`• Follow-Up: ${diagnosis.treatment_and_lifestyle_plan.follow_up_timeline}`, 9.5, true)

  // Disclaimer
  addHeading('Medical Disclaimer', [100, 116, 139])
  addWrapped(diagnosis.medical_disclaimer, 8.5, false, [100, 116, 139])

  const safeName = (filename || 'clinical_report').replace(/\.[^.]+$/, '')
  doc.save(`${safeName}_consultation_summary.pdf`)
}
